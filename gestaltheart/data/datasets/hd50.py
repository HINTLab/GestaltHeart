"""HD50: the tetrahedral four-chamber meshes of Zenodo record 19351401, and the masks of their cases.

The record holds one zip file per case.  ``extract`` copies out of each zip the files that the masks need, flat into
``<meshes>/<case>/``: the CARP mesh (``.pts``, node coordinates in micrometres; ``.elem``, tetrahedra with their
tags), the two tag tables, the four endocardial surfaces, the epicardial surface and the cavity volumes of the
mechanics simulation.

``process`` rasterizes the mesh of a case into masks in the common frame:

1. The Bachmann bundle (tag 26) lies in both atrial walls.  Each of its tetrahedra goes to the LA wall (tag 3) or the
   RA wall (tag 4), whichever holds the nearer tetrahedron centre; a tie goes to the LA.  A piece of one wall (its
   tag and its half of the bundle, tetrahedra connected through shared nodes) that holds no tetrahedron of the
   wall's own tag but touches the other wall is then given to the other wall; a piece that touches neither stays.
   No tetrahedron is added or removed.
2. The grid is centred on the bounding box of the nodes and keeps a margin of ten voxels along its longest extent.
3. A voxel takes the code of a tetrahedron that holds its centre.  The codes are painted in ``RASTER_ORDER``, so
   where tetrahedra of two codes share a face, the later code wins.
4. ``SLOT_OF_CODE`` turns the codes into structures.  The rings of the veins and the AV plane are no structure,
   but they close the shell.
5. The blood pools are the holes of the union of all codes.  The four largest are told apart by the walls around
   them; the LV and RV pools are the structures LV and RV, the atrial pools are written as ``cavity_LA.nii.gz`` and
   ``cavity_RA.nii.gz`` and are not trained on.
6. The heart that sets the normalization by the heart (``d5_heart_mask.nii.gz``) is the union with its holes filled.
7. The anterior-posterior flip of ``frame.orientation``.

The files of a case are named as for the other datasets (``masks.py``).  The key of HD50 on disk is ``zenodo_hd``.
"""

from __future__ import annotations

import itertools
import shutil
import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from gestaltheart import structures
from gestaltheart.data import checks, frame, io, masks

DATASET = "zenodo_hd"  # the key of HD50 in the data products
NUMBER_OF_CASES = 50

# ---- the files of the record

# The files of a case inside its zip file, under ``<case>/``.
MESH_FILES = (
    "myocardium_AV_FEC_BB_lvrv.pts",
    "myocardium_AV_FEC_BB_lvrv.elem",
    "tags_lvrv.json",
    "electrophisiology/tags_EP.json",
    "LV_endo.surf",
    "RV_endo.surf",
    "LA_endo.surf",
    "RA_endo.surf",
    "epicardium_for_sim.surf",
    "mechanics/lv_endo.vol.dat",
    "mechanics/rv_endo.vol.dat",
    "mechanics/la_endo.vol.dat",
    "mechanics/ra_endo.vol.dat",
)
RECORD_FILES = ("dataset_info.csv", "record.json", "manifest.tsv")  # copied to the root of the meshes when present
REPORT_FILE = "extract_report.json"
# The head of the report, as in the paper's extraction, which read the zip files out of an archive of the record.
_REPORT_HEAD = {
    "source_archive": "dataset_archives/zenodo_19351401_four_chamber_ct.tar.zst",
    "units": "CARP .pts coordinates are micrometres",
}
_MESH = "myocardium_AV_FEC_BB_lvrv"

# ---- tags, codes and structures

TAGS = tuple(range(1, 30))  # the element tags of the meshes (tags_lvrv.json)
LA_WALL, RA_WALL, BUNDLE = 3, 4, 26  # the tags of the atrial walls and of the Bachmann bundle
BUNDLE_LA, BUNDLE_RA = BUNDLE, 30  # the codes of the bundle's tetrahedra given to the LA and to the RA wall
SLOT_OF_TAG = {
    1: 10,  # LV wall
    2: 16,  # RV wall
    3: 17,  # LA wall
    4: 18,  # RA wall
    5: 26,  # aortic wall stump
    6: 27,  # pulmonary artery wall stump
    7: 19,  # mitral valve plane
    8: 20,  # tricuspid valve plane
    9: 21,  # aortic valve plane
    10: 28,  # pulmonary valve plane ("PV" in tags_lvrv.json, not the pulmonary veins)
    11: 22,  # orifice caps: LSPV, LIPV, RSPV, RIPV, LAA, SVC, IVC
    12: 23,
    13: 24,
    14: 25,
    15: 31,
    16: 29,
    17: 30,
    25: 10,  # FEC_LV: the endocardial layer of the LV
    28: 16,  # FEC_RV: the endocardial layer of the RV free wall
    29: 10,  # FEC_SV: the RV side of the septum, which belongs to the LV wall
}
SLOT_OF_CODE = {**SLOT_OF_TAG, BUNDLE_LA: 17, BUNDLE_RA: 18}  # in this order in the metadata
DROPPED_TAGS = (18, 19, 20, 21, 22, 23, 24, 27)  # the rings of the veins and of the LAA, the AV plane
RASTER_ORDER = tuple(range(1, BUNDLE)) + (BUNDLE_LA, BUNDLE_RA) + tuple(range(BUNDLE + 1, 30))
WALL_CODES = {"LV": (1, 25), "RV": (2, 28, 29), "LA": (3,), "RA": (4,)}  # what lines each pool; not the shared bundle
POOL_SLOTS = {"LV": 9, "RV": 4}
POOL_FILES = {"LA": "cavity_LA.nii.gz", "RA": "cavity_RA.nii.gz"}
_ATRIAL_WALLS = {"LA": (LA_WALL, BUNDLE_LA), "RA": (RA_WALL, BUNDLE_RA)}  # the tag and the bundle code of each wall
EPSILON = 1e-9  # a voxel centre this close outside a tetrahedron still belongs to it

# Texts of the metadata.
_BUNDLE_RULE = (
    "per tet: nearer of nearest LA-wall (tag 3) / RA-wall (tag 4) tet centre; ties -> LA"
    "; then islands of one side that touch the other side are handed over"
)
_ISLAND_RULE = (
    "vertex-connected pieces of one side (native tag + its BB half) with no native tet that "
    "touch the other side are handed to the other side; tets are never added or removed"
)
_RASTER_RULE = (
    "voxel centre inside a closed tet (barycentric >= -1e-9); one raw-code map written in "
    "raster_order, later codes overwrite earlier ones on shared faces"
)
_RASTER_CODES = {
    "1-29": "raw elemTag",
    "26": "BB tets assigned to the LA wall",
    "30": "BB tets assigned to the RA wall",
}
_INFO_FIELDS = ("Case", "ID", "Translation_case", "Status", "Sex")  # of dataset_info.csv, copied into the metadata


# ---- extraction


def extract(zips_dir: Path, output: Path) -> dict[str, dict]:
    """Copy the mesh files of every case out of its zip file, and the files of the record to the root of ``output``.

    ``zips_dir`` holds the 50 zip files of the record (``<case>.zip``) and ``dataset_info.csv``.  Writes
    ``<output>/<case>/`` and ``<output>/extract_report.json``; returns, per case, the number of files found and the
    files missing.
    """
    zips_dir, output = Path(zips_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    zips = sorted(zips_dir.glob("*.zip"))
    if len(zips) != NUMBER_OF_CASES:
        raise SystemExit(f"expected 50 zips in {zips_dir}, found {len(zips)}")
    report = {}
    for path in zips:
        found = extract_case(path, output / path.stem)
        report[path.stem] = {"n_files": len(found), "missing": [name for name in MESH_FILES if name not in found]}
    for name in RECORD_FILES:
        if (zips_dir / name).is_file():
            shutil.copy2(zips_dir / name, output / name)
    io.write_json(output / REPORT_FILE, {**_REPORT_HEAD, "cases": report})
    return report


def extract_case(zip_path: Path, case_dir: Path) -> list[str]:
    """Copy the mesh files of one case into ``case_dir``, without their subdirectories; returns those found."""
    case = Path(zip_path).stem
    case_dir.mkdir(parents=True, exist_ok=True)
    found = []
    with zipfile.ZipFile(zip_path) as archive:
        members = set(archive.namelist())
        for name in MESH_FILES:
            if f"{case}/{name}" not in members:
                continue
            with archive.open(f"{case}/{name}") as source, open(case_dir / Path(name).name, "wb") as target:
                shutil.copyfileobj(source, target, length=1 << 22)
            found.append(name)
    return found


# ---- cases and their files


def find_cases(meshes: Path) -> list[Path]:
    """The directory of every case written by ``extract``, sorted."""
    return sorted(path for path in Path(meshes).iterdir() if path.is_dir())


def case_id(case_dir: Path) -> str:
    """The name of the case: the name of its directory and of its zip file."""
    return Path(case_dir).name


def read_dataset_info(path: Path) -> dict[str, dict]:
    """The rows of ``dataset_info.csv`` of the record, by case."""
    table = pd.read_csv(path)
    return {str(row["Case"]): row.to_dict() for _, row in table.iterrows()}


def read_nodes_mm(path: Path) -> np.ndarray:
    """The nodes of a ``.pts`` file in millimetres, ``[N, 3]`` float64 (the file holds micrometres)."""
    count = _count_in_header(path)
    nodes = pd.read_csv(
        path, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2], dtype=np.float64, engine="c"
    ).to_numpy()
    if nodes.shape != (count, 3):
        raise ValueError(f"{path.name}: expected {count} points, got {nodes.shape}")
    return nodes / 1000.0


def read_tetrahedra(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The tetrahedra of an ``.elem`` file: their nodes ``[M, 4]`` int64 and their tags ``[M]`` int32."""
    count = _count_in_header(path)
    table = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2, 3, 4, 5], engine="c")
    if len(table) != count:
        raise ValueError(f"{path.name}: expected {count} elements, got {len(table)}")
    kinds = set(table[0].unique().tolist())
    if kinds != {"Tt"}:
        raise ValueError(f"{path.name}: non-tet element types {kinds}")
    return table[[1, 2, 3, 4]].to_numpy(np.int64), table[5].to_numpy(np.int32)


def read_surface_nodes(path: Path) -> np.ndarray:
    """The nodes of the triangles of a ``.surf`` file, sorted, each once."""
    table = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, usecols=[1, 2, 3], engine="c")
    return np.unique(table.to_numpy(np.int64).ravel())


def _count_in_header(path: Path) -> int:
    with open(path, encoding="utf-8", errors="ignore") as lines:
        return int(lines.readline().split()[0])


# ---- the Bachmann bundle


def split_bundle(centres: np.ndarray, tags: np.ndarray) -> tuple[np.ndarray, dict]:
    """The code of every tetrahedron: its tag, the bundle given to the wall with the nearer tetrahedron centre.

    A tetrahedron of the bundle keeps code 26 (LA wall) unless the nearest RA-wall centre is strictly nearer than
    the nearest LA-wall centre (code 30).  Returns the codes and the counts that the metadata records.
    """
    codes = tags.astype(np.int32)
    bundle = np.flatnonzero(tags == BUNDLE)
    if bundle.size == 0:
        return codes, {"n_bb_tets": 0}
    to_la, _ = cKDTree(centres[tags == LA_WALL]).query(centres[bundle])
    to_ra, _ = cKDTree(centres[tags == RA_WALL]).query(centres[bundle])
    nearer_ra = to_ra < to_la
    codes[bundle[nearer_ra]] = BUNDLE_RA
    return codes, {
        "n_bb_tets": int(bundle.size),
        "n_to_la": int((~nearer_ra).sum()),
        "n_to_ra": int(nearer_ra.sum()),
        "frac_to_la": float((~nearer_ra).mean()),
    }


def node_components(cells: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """The component of each tetrahedron of ``selected`` (indices into ``cells``): tetrahedra sharing a node meet."""
    count = int(selected.size)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    nodes, node_of_corner = np.unique(cells[selected].ravel(), return_inverse=True)
    rows = np.repeat(np.arange(count), 4)
    graph = coo_matrix(
        (np.ones(rows.size, dtype=np.int8), (rows, count + node_of_corner.ravel())), shape=(count + nodes.size,) * 2
    )
    _, component = connected_components(graph, directed=False)
    return component[:count]


def wall_islands(cells: np.ndarray, codes: np.ndarray, side: str) -> list[np.ndarray]:
    """The pieces of one atrial wall (its tag and its half of the bundle) that hold no tetrahedron of its tag."""
    tag, half = _ATRIAL_WALLS[side]
    selected = np.flatnonzero(np.isin(codes, (tag, half)))
    component = node_components(cells, selected)
    with_tag = np.unique(component[codes[selected] == tag])
    return [selected[component == piece] for piece in np.setdiff1d(np.unique(component), with_tag)]


def hand_over_islands(
    cells: np.ndarray, codes: np.ndarray, volumes: np.ndarray, node_count: int, max_rounds: int = 4
) -> tuple[np.ndarray, dict]:
    """Give every island of one atrial wall that touches the other wall to the other wall.

    An island (``wall_islands``) is made of bundle tetrahedra only.  It touches the other wall when it shares a node
    with the other wall's tag or half of the bundle.  Islands that touch neither wall stay and are reported.  Only
    the bundle codes change.  Returns the codes and the record of the metadata.
    """
    codes = codes.copy()
    moved: list[dict] = []
    for round_number in range(1, max_rounds + 1):
        changed = False
        for side, other in (("LA", "RA"), ("RA", "LA")):
            islands = wall_islands(cells, codes, side)
            if not islands:
                continue
            other_tag, other_half = _ATRIAL_WALLS[other]
            other_nodes = np.zeros(node_count, dtype=bool)
            other_nodes[cells[np.isin(codes, (other_tag, other_half))].ravel()] = True
            tag_nodes = np.zeros(node_count, dtype=bool)
            tag_nodes[cells[codes == other_tag].ravel()] = True
            for island in islands:
                touched = cells[island].ravel()
                if not other_nodes[touched].any():
                    continue
                if not np.all(codes[island] == _ATRIAL_WALLS[side][1]):
                    raise AssertionError(f"{side} island holds non-BB tets")
                codes[island] = other_half
                moved.append(
                    {
                        "round": round_number,
                        "from": side,
                        "to": other,
                        "n_tets": int(island.size),
                        "mm3": float(volumes[island].sum()),
                        "touches_other_native_tag": bool(tag_nodes[touched].any()),
                    }
                )
                changed = True
        if not changed:
            break
    left = {
        side: [float(volumes[island].sum()) for island in wall_islands(cells, codes, side)] for side in _ATRIAL_WALLS
    }
    return codes, {
        "island_rule": _ISLAND_RULE,
        "islands_moved": moved,
        "n_islands_moved": len(moved),
        "island_mm3_moved": float(sum(island["mm3"] for island in moved)),
        "islands_left_mm3": left,
    }


def tetrahedron_volumes(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The volume of every tetrahedron, in the cube of the unit of ``points``."""
    corners = points[cells]
    edge_1, edge_2, edge_3 = (corners[:, k] - corners[:, 0] for k in (1, 2, 3))
    return np.abs(np.einsum("ij,ij->i", edge_1, np.cross(edge_2, edge_3))) / 6.0


def assign_bundle(points: np.ndarray, cells: np.ndarray, tags: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    """The code of every tetrahedron (step 1 of the module docstring), the record of the bundle, the volumes."""
    codes, record = split_bundle(points[cells].mean(axis=1), tags)
    volumes = tetrahedron_volumes(points, cells)
    codes, islands = hand_over_islands(cells, codes, volumes, points.shape[0])
    record.update(islands)
    record["n_to_la_final"] = int((codes == BUNDLE_LA).sum())
    record["n_to_ra_final"] = int((codes == BUNDLE_RA).sum())
    record["island_fix"] = True
    return codes, record, volumes


# ---- rasterization


class MeshGrid(NamedTuple):
    """The grid of a mesh, in millimetres along the axes of the mesh."""

    first: np.ndarray  # the lowest node coordinates
    last: np.ndarray  # the highest
    centre: np.ndarray  # the centre of the grid, of the bounding box of the nodes
    extent: np.ndarray  # the extent of the bounding box
    cube_mm: float  # the edge of the grid
    voxel_mm: float  # the edge of a voxel

    @property
    def origin(self) -> np.ndarray:
        """The centre of voxel (0, 0, 0)."""
        return self.centre - frame.CENTRE_INDEX * self.voxel_mm


def mesh_grid(points: np.ndarray) -> MeshGrid:
    """The grid of a mesh: centred on the bounding box of its nodes, with a margin along the longest extent."""
    first, last = points.min(axis=0), points.max(axis=0)
    centre = (first + last) / 2.0
    extent = last - first
    cube = float(extent.max()) * frame.GRID_SIZE / (frame.GRID_SIZE - 2 * frame.MARGIN_VOXELS)
    return MeshGrid(first, last, centre, extent, cube, cube / frame.GRID_SIZE)


def rasterize(index: np.ndarray, cells: np.ndarray, codes: np.ndarray, chunk: int = 150_000) -> np.ndarray:
    """The code of every voxel of the grid, int16; 0 where no tetrahedron holds the voxel centre.

    ``index`` holds the nodes in grid index units (an integer is a voxel centre).  A voxel belongs to a tetrahedron
    when its centre lies in the closed tetrahedron, its barycentric coordinates >= -1e-9.  The codes are painted in
    ``RASTER_ORDER``, a later code over an earlier one.  Within a code the tetrahedra go by the size of the box of
    voxel centres that they may hold, so that each chunk of ``chunk`` tetrahedra loops over a small box of offsets.
    """
    size = frame.GRID_SIZE
    labels = np.zeros((size,) * 3, dtype=np.int16)
    corners = index[cells]
    first = np.maximum(np.ceil(corners.min(axis=1) - EPSILON).astype(np.int64), 0)
    last = np.minimum(np.floor(corners.max(axis=1) + EPSILON).astype(np.int64), size - 1)
    del corners
    span = last - first + 1
    holds_a_centre = (span > 0).all(axis=1)
    for code in RASTER_ORDER:
        selected = np.flatnonzero((codes == code) & holds_a_centre)
        selected = selected[np.argsort(np.prod(span[selected], axis=1), kind="stable")]
        for start in range(0, selected.size, chunk):
            part = selected[start : start + chunk]
            _paint(labels, index[cells[part]], first[part], span[part], code)
    return labels


def _paint(labels: np.ndarray, corners: np.ndarray, first: np.ndarray, span: np.ndarray, code: int) -> None:
    """Paint ``code`` into the voxels whose centres lie in the tetrahedra with these corners ``[m, 4, 3]``."""
    origin = corners[:, 0]
    edges = np.stack([corners[:, 1] - origin, corners[:, 2] - origin, corners[:, 3] - origin], axis=2)  # columns
    valid = np.abs(np.linalg.det(edges)) > 1e-12  # a flat tetrahedron holds no voxel
    if not valid.any():
        return
    inverse = np.zeros_like(edges)
    inverse[valid] = np.linalg.inv(edges[valid])
    largest = span[valid].max(axis=0)
    for dx, dy, dz in itertools.product(range(int(largest[0])), range(int(largest[1])), range(int(largest[2]))):
        mine = valid & (span[:, 0] > dx) & (span[:, 1] > dy) & (span[:, 2] > dz)
        if not mine.any():
            continue
        voxels = first[mine] + np.array([dx, dy, dz], dtype=np.int64)
        weights = np.einsum("kij,kj->ki", inverse[mine], voxels - origin[mine])
        inside = (weights >= -EPSILON).all(axis=1) & (weights.sum(axis=1) <= 1.0 + EPSILON)
        if inside.any():
            hit = voxels[inside]
            labels[hit[:, 0], hit[:, 1], hit[:, 2]] = code


# ---- structures and blood pools


def blood_pools(labels: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """The four blood pools by name, the union of the codes with its holes filled, and the record of the holes.

    The four largest holes are the pools.  Each is named for the walls around it: of the 24 ways to give the four
    names to the four holes, the one with the largest sum of wall contact (``wall_contact``) wins, the first on a tie.
    """
    union = labels > 0
    filled = ndi.binary_fill_holes(union)
    holes, count = ndi.label(filled & ~union)
    if count < 4:
        raise ValueError(f"only {count} enclosed cavities")
    sizes = np.bincount(holes.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    largest = [int(i) + 1 for i in order[:4]]
    names = list(WALL_CODES)
    contact, contact_record = wall_contact(labels, holes, largest)
    best, best_score = None, -1.0
    for names_of_holes in itertools.permutations(range(4)):
        score = sum(contact[hole, names_of_holes[hole]] for hole in range(4))
        if score > best_score:
            best, best_score = names_of_holes, score
    pools = {names[best[hole]]: holes == largest[hole] for hole in range(4)}
    rest = [int(sizes[i]) for i in order[4:]]
    record = {
        "n_enclosed_components": int(count),
        "top4_voxels": [int(sizes[label - 1]) for label in largest],
        "top4_assigned": [names[best[hole]] for hole in range(4)],
        "top4_wall_contact_fraction": contact_record,
        "leftover_components": len(rest),
        "leftover_voxels_total": int(sum(rest)),
        "leftover_voxels_max": int(max(rest)) if rest else 0,
    }
    return pools, filled, record


def wall_contact(labels: np.ndarray, holes: np.ndarray, hole_labels: Sequence[int]) -> tuple[np.ndarray, list[dict]]:
    """For each hole and each pool name, the share of the coded voxels around the hole that carry that pool's walls.

    Returns the shares ``[hole, name]`` (names in the order of ``WALL_CODES``) and the same rounded to four digits.
    """
    contact = np.zeros((len(hole_labels), len(WALL_CODES)))
    record = []
    for row, label in enumerate(hole_labels):
        hole = holes == label
        around = ndi.binary_dilation(hole) & ~hole
        codes, counts = np.unique(labels[around], return_counts=True)
        total = max(int(counts[codes > 0].sum()), 1)
        shares = {}
        for column, (name, wall) in enumerate(WALL_CODES.items()):
            touching = int(counts[np.isin(codes, wall)].sum())
            contact[row, column] = touching / total
            shares[name] = round(touching / total, 4)
        record.append(shares)
    return contact, record


def structure_masks(
    labels: np.ndarray, codes: np.ndarray, volumes: np.ndarray, voxel_mm: float
) -> tuple[dict[int, np.ndarray], dict]:
    """The mask of every structure from the codes, and its rasterized volume against the volume of its tetrahedra."""
    found: dict[int, np.ndarray] = {}
    for code, slot in SLOT_OF_CODE.items():
        mask = labels == code
        found[slot] = mask if slot not in found else (found[slot] | mask)
    volume_checks = {}
    for slot in sorted(found):
        slot_codes = [code for code, s in SLOT_OF_CODE.items() if s == slot]
        tetrahedra_mm3 = float(volumes[np.isin(codes, slot_codes)].sum())
        voxels = int(found[slot].sum())
        volume_checks[str(slot)] = {
            "codes": slot_codes,
            "raster_mm3": voxels * voxel_mm**3,
            "tet_mm3": tetrahedra_mm3,
            "ratio": None if tetrahedra_mm3 == 0 else voxels * voxel_mm**3 / tetrahedra_mm3,
        }
    return found, volume_checks


# ---- a case


def present_tags(tags: np.ndarray) -> list[int]:
    """The tags of a mesh, sorted, each once; refuses a tag that is not one of ``TAGS``."""
    present = sorted(int(tag) for tag in np.unique(tags))
    unknown = [tag for tag in present if tag not in TAGS]
    if unknown:
        raise ValueError(f"unexpected elemTags {unknown}")
    return present


def process(case_dir: Path, output_root: Path, dataset_info: Mapping[str, dict]) -> dict:
    """The masks of one case, written to ``<output_root>/zenodo_hd/<case>/``; returns the checks of the case.

    ``dataset_info`` holds the rows of ``dataset_info.csv`` (``read_dataset_info``): the pools are compared with the
    cavity volumes of the record, except in a case without a row.
    """
    case_dir = Path(case_dir)
    start = time.time()
    points = read_nodes_mm(case_dir / f"{_MESH}.pts")
    cells, tags = read_tetrahedra(case_dir / f"{_MESH}.elem")
    tags_present = present_tags(tags)
    codes, bundle, volumes = assign_bundle(points, cells, tags)
    grid = mesh_grid(points)
    labels = rasterize((points - grid.origin) / grid.voxel_mm, cells, codes)
    raster_seconds = time.time() - start
    found, volume_checks = structure_masks(labels, codes, volumes, grid.voxel_mm)
    pools, filled, holes = blood_pools(labels)
    info = dataset_info.get(case_dir.name)
    case_checks = {
        "per_class": volume_checks,
        "cavities": _pool_volumes(pools, grid.voxel_mm, info),
        "cavity_info": holes,
        "bb_split": bundle,
    }
    for name, slot in POOL_SLOTS.items():
        found[slot] = pools[name]
    case_checks["endo_surface_touch"] = _endocardial_contact(case_dir, cells, codes, points.shape[0])
    case_checks["wall_components"] = {str(slot): _pieces(found[slot]) for slot in (17, 18)}
    case_checks["fine_multi_voxels"] = checks.overlap_voxels(
        found[slot] for slot in sorted(found) if slot not in structures.PARENT_IDS
    )
    written = _write_case(
        case_dir,
        Path(output_root),
        grid,
        found,
        pools,
        filled,
        bundle=bundle,
        holes=holes,
        tags=tags_present,
        info=info,
    )
    return {
        "case": case_dir.name,
        "voxel_mm": grid.voxel_mm,
        "observed": written,
        "n_tets": int(cells.shape[0]),
        "raster_seconds": round(raster_seconds, 1),
        "checks": case_checks,
    }


def _pool_volumes(pools: Mapping[str, np.ndarray], voxel_mm: float, info: Mapping[str, Any] | None) -> dict:
    """The volume of each pool in ml, against the cavity volume of the record minus its change (``delta_Vol``)."""
    volume_checks = {}
    for name, pool in pools.items():
        ml = float(pool.sum()) * voxel_mm**3 / 1000.0
        reference = None
        if info is not None:
            reference = float(info[f"Vol_{name}"]) - float(info[f"delta_Vol_{name}"])
        volume_checks[name] = {
            "raster_ml": ml,
            "vol_minus_delta_ml": reference,
            "diff_ml": None if reference is None else ml - reference,
        }
    return volume_checks


def _endocardial_contact(case_dir: Path, cells: np.ndarray, codes: np.ndarray, node_count: int) -> dict:
    """For the LA and RA endocardial surfaces of the record, the share of their nodes on each atrial wall."""
    wall_nodes = {}
    for slot in (17, 18):
        nodes = np.zeros(node_count, dtype=bool)
        nodes[cells[np.isin(codes, [code for code, s in SLOT_OF_CODE.items() if s == slot])].ravel()] = True
        wall_nodes[slot] = nodes
    contact = {}
    for name in ("LA", "RA"):
        path = case_dir / f"{name}_endo.surf"
        if path.is_file():
            nodes = read_surface_nodes(path)
            contact[name] = {
                "n_nodes": int(nodes.size),
                "frac_touch_LAWall17": float(wall_nodes[17][nodes].mean()),
                "frac_touch_RAWall18": float(wall_nodes[18][nodes].mean()),
            }
    return contact


def _pieces(mask: np.ndarray) -> dict:
    """The number of pieces of a mask (voxels connected through faces) and the share of the largest."""
    pieces, count = ndi.label(mask)
    sizes = np.bincount(pieces.ravel())[1:]
    return {"n_components": int(count), "largest_fraction": float(sizes.max() / sizes.sum()) if count else None}


def _write_case(
    case_dir: Path,
    output_root: Path,
    grid: MeshGrid,
    found: Mapping[int, np.ndarray],
    pools: Mapping[str, np.ndarray],
    filled: np.ndarray,
    **record: Any,
) -> list[int]:
    """Write the structures that are not empty, the atrial pools, the heart and, last, the metadata, in the frame.

    ``record`` is passed to ``_metadata_fields``.  Returns the structures written.
    """
    orientation = frame.orientation(DATASET, case_dir.name)
    case_out = output_root / DATASET / case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)
    written = []
    for slot in sorted(found):
        if found[slot].any():
            io.write_mask(case_out / masks.mask_file(slot), frame.orient(found[slot], orientation), grid.voxel_mm)
            written.append(slot)
    for name, file_name in POOL_FILES.items():
        io.write_mask(case_out / file_name, frame.orient(pools[name], orientation), grid.voxel_mm)
    io.write_mask(case_out / masks.HEART_MASK_FILE, frame.orient(filled, orientation), grid.voxel_mm)
    fields = _metadata_fields(case_dir, case_out, grid, orientation, found, written, filled, **record)
    io.write_json(case_out / masks.METADATA_FILE, masks.case_metadata(case_dir.name, DATASET, written, fields))
    return written


def _metadata_fields(
    case_dir: Path,
    case_out: Path,
    grid: MeshGrid,
    orientation: str,
    found: Mapping[int, np.ndarray],
    written: Sequence[int],
    filled: np.ndarray,
    *,
    bundle: dict,
    holes: dict,
    tags: list[int],
    info: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """What HD50 adds to ``metadata.json``, in the keys and words of the first version of the data format."""
    whole_grid = [[0, frame.LAST_INDEX]] * 3  # a mesh has no field of view: every voxel was seen
    return {
        "pipeline_version": masks.PIPELINE_VERSION,
        "canonical_mask_dir": str(case_out),
        "written_class_ids": list(written),
        "written_class_names": {str(slot): structures.NAMES[slot] for slot in written},
        "vanished_class_ids": [slot for slot in sorted(found) if not found[slot].any()],
        "voxel_mm_source": None,
        "voxel_mm": grid.voxel_mm,
        "cube_mm": grid.cube_mm,
        "centre_mm": grid.centre.tolist(),
        "center_mm": grid.centre.tolist(),
        "extent_mm": grid.extent.tolist(),
        "bbox_mm": [grid.first.tolist(), grid.last.tolist()],
        "pad_voxels": frame.MARGIN_VOXELS,
        "affine": "diag(t, t, t, 1): local mm frame, not the patient affine; see source_to_canonical",
        "resample_method": "mesh_raster",
        "raster_rule": _RASTER_RULE,
        "raster_order": list(RASTER_ORDER),
        "raster_codes": dict(_RASTER_CODES),
        "code_to_class": {str(code): int(slot) for code, slot in SLOT_OF_CODE.items()},
        "dropped_tags_not_classes": list(DROPPED_TAGS),
        "bb_split": {"rule": _BUNDLE_RULE, **bundle},
        "icframe_op": orientation,
        "d5_heart": {
            "file": masks.HEART_MASK_FILE,
            "definition": masks.HEART_DEFINITION[DATASET],
            "voxels": int(filled.sum()),
        },
        "pool_files": dict(POOL_FILES),
        "pool_to_class": dict(POOL_SLOTS),
        "cavities": holes,
        "derived_classes": {},
        "source_support_canonical": whole_grid,
        "scan_support_canonical": whole_grid,
        "source_path": str(case_dir),
        "mesh_tags_present": tags,
        "dataset_info_row": None if info is None else {key: info[key] for key in _INFO_FIELDS},
        "source_to_canonical": {
            "canonical_to_input": {
                "canonical_to_preop_index": frame.FRAME_TO_GRID[orientation],
                "preop_index_to_mesh_mm": "x_mm = center_mm + (i - 127.5) * voxel_mm   (mesh axes, mm)",
            },
            "input_to_patient": {
                "mesh_units": "um",
                "mesh_mm": "x_mm = x_um / 1000",
                "mesh_axes_vs_imagecas": "LR and SI as ImageCAS, AP reversed (checked on 10 raw meshes)",
            },
        },
    }
