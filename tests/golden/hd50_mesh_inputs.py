"""Synthetic inputs of the HD50 steps: CARP meshes, the zip files of a record, pieces of atrial walls, label maps.

A mesh is built on a lattice of cubes, each cut into the six tetrahedra of the Kuhn triangulation, with jittered
nodes.  Four hollow boxes are the chambers: the ventricles below, the atria above, with the mitral and tricuspid
planes in the floors of the atria; the walls carry the endocardial layers, the valve planes, the orifice caps, rings
and wall stumps.  A small hollow box of the AV-plane tag leaves a fifth, small hole.  The Bachmann bundle (tag 26)
bridges the gap between the atria.  A second piece of it is attached to one atrial wall and reaches towards the
other: its far end is nearer the other wall, so the split gives it to the other wall, where it is an island that
touches the first wall's half of the bundle and is handed back.  A loose piece touches neither wall and stays.

    ``a``   the bump on the RA wall; a flat tetrahedron (two equal corners) and a tetrahedron too small to hold a
            voxel centre; listed in dataset_info.csv
    ``b``   anisotropic lattice, the bump on the LA wall; the LAA cap is only a tetrahedron too small to hold a voxel
            centre (the structure vanishes); no LA_endo.surf; not listed in dataset_info.csv
    ``c``   as ``a`` without the bundle
"""

from __future__ import annotations

import itertools
import zipfile
from pathlib import Path

import numpy as np

CASES = {"a": "SYNA", "b": "SYNB", "c": "SYNC"}
MESH = "myocardium_AV_FEC_BB_lvrv"
# The members of a zip file of the record that the extraction copies, under ``<case>/``.
ZIP_MEMBERS = (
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

_LV, _RV = ((3, 9), (3, 9), (3, 9)), ((14, 20), (3, 9), (3, 9))
_LA, _RA = ((3, 9), (3, 9), (9, 15)), ((14, 20), (3, 9), (9, 15))
_SETTINGS = {  # spacing of the lattice (micrometres), offset, jitter (share of a cell), seed
    "a": ((4000.0, 4000.0, 4000.0), (21000.0, -3500.0, 120000.0), 0.08, 11),
    "b": ((3600.0, 4700.0, 4100.0), (-8000.0, 52000.0, 3000.0), 0.09, 12),
    "c": ((4000.0, 4000.0, 4000.0), (21000.0, -3500.0, 120000.0), 0.08, 11),
}


def _box(cells: dict, ranges, tag: int) -> None:
    """The cells on the boundary of a box (inclusive ranges) get ``tag``."""
    (x0, x1), (y0, y1), (z0, z1) = ranges
    for i, j, k in itertools.product(range(x0, x1 + 1), range(y0, y1 + 1), range(z0, z1 + 1)):
        if i in (x0, x1) or j in (y0, y1) or k in (z0, z1):
            cells[(i, j, k)] = tag


def _fill(cells: dict, xs, ys, zs, tag: int) -> None:
    for cell in itertools.product(xs, ys, zs):
        cells[cell] = tag


def lattice_cells(variant: str) -> dict[tuple[int, int, int], int]:
    """The tag of every cell of the lattice that the mesh fills."""
    cells: dict[tuple[int, int, int], int] = {}
    _box(cells, _LV, 1)
    _box(cells, _RV, 2)
    _box(cells, _LA, 3)
    _box(cells, _RA, 4)
    _fill(cells, range(4, 9), range(4, 9), [9], 1)  # floor of the LA: the LV wall ...
    _fill(cells, range(5, 8), range(5, 8), [9], 7)  # ... and the mitral plane in its middle
    _fill(cells, range(15, 20), range(4, 9), [9], 2)
    _fill(cells, range(16, 19), range(5, 8), [9], 8)  # tricuspid plane
    _fill(cells, range(4, 9), [3], range(4, 8), 25)  # FEC_LV
    _fill(cells, range(15, 20), [3], range(4, 9), 28)  # FEC_RV
    _fill(cells, [14], range(4, 9), range(4, 9), 29)  # FEC_SV
    _fill(cells, range(5, 7), [9], range(5, 7), 9)  # AV plane, aortic stump outside, AV_plane tag beside
    _fill(cells, range(5, 7), range(10, 12), range(5, 7), 5)
    _fill(cells, [7], [9], range(5, 7), 27)
    _fill(cells, range(16, 18), [9], range(5, 7), 10)  # pulmonary valve plane and stump
    _fill(cells, range(16, 18), range(10, 12), range(5, 7), 6)
    caps = {11: (3, 5, 11), 12: (3, 5, 13), 13: (5, 9, 11), 14: (7, 9, 13), 15: (5, 3, 12)}
    if variant == "b":
        del caps[15]  # the LAA cap is only the tiny tetrahedron of ``mesh``
    for tag, cell in caps.items():
        cells[cell] = tag  # caps of the LA
    for tag, cell in {21: (3, 6, 11), 22: (3, 6, 13), 23: (6, 9, 11), 24: (8, 9, 13), 18: (7, 3, 12)}.items():
        cells[cell] = tag  # their rings
    for tag, cell in {16: (16, 5, 15), 17: (20, 5, 11), 19: (18, 5, 15), 20: (20, 6, 11)}.items():
        cells[cell] = tag  # caps and rings of the RA
    _box(cells, ((22, 24), (3, 5), (3, 5)), 27)  # a small hollow box: the fifth hole
    if variant == "c":
        return cells
    _fill(cells, range(10, 14), range(6, 9), range(12, 15), 26)  # the bundle between the atria
    bump = range(11, 14) if variant == "a" else range(10, 13)  # on the RA wall (a) or on the LA wall (b)
    _fill(cells, bump, range(3, 5), range(10, 12), 26)
    cells[(11, 12, 12)] = 26  # loose
    return cells


def mesh(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes (micrometres), tetrahedra and tags of one synthetic case."""
    spacing, offset, jitter, seed = _SETTINGS[variant]
    rng = np.random.default_rng(seed)
    node_of: dict[tuple[int, int, int], int] = {}
    elements, tags = [], []
    for (i, j, k), tag in sorted(lattice_cells(variant).items()):
        for order in itertools.permutations(range(3)):
            corner = [i, j, k]
            corners = [tuple(corner)]
            for axis in order:
                corner = corner.copy()
                corner[axis] += 1
                corners.append(tuple(corner))
            elements.append([node_of.setdefault(c, len(node_of)) for c in corners])
            tags.append(tag)
    lattice = np.array(list(node_of), dtype=np.float64)
    points = (lattice + rng.uniform(-jitter, jitter, lattice.shape)) * np.asarray(spacing) + np.asarray(offset)
    elements.append([elements[0][0], elements[0][0], elements[0][1], elements[0][2]])  # flat
    tags.append(9)
    points, tiny = _with_tiny_tetrahedron(points)
    elements.append(tiny)
    tags.append(15 if variant == "b" else 13)
    return points, np.asarray(elements, dtype=np.int64), np.asarray(tags, dtype=np.int64)


def _with_tiny_tetrahedron(points: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Four nodes inside the grid whose tetrahedron holds no voxel centre (0.2 to 0.4 voxel past a centre)."""
    first, last = points.min(axis=0) / 1000.0, points.max(axis=0) / 1000.0
    voxel = float((last - first).max()) * 256 / 236 / 256
    origin = (first + last) / 2.0 - 127.5 * voxel
    base = np.array([120.2, 130.2, 140.2])
    corners = np.array([base, base + [0.2, 0, 0], base + [0, 0.2, 0], base + [0, 0, 0.2]])
    new = (origin + corners * voxel) * 1000.0
    start = len(points)
    return np.concatenate([points, new]), [start, start + 1, start + 2, start + 3]


def few_tetrahedra(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Three tetrahedra of every code of a mesh of ``mesh``, its flat one and its tiny one, and their codes.

    The flat tetrahedron gets code 27, which no other chosen tetrahedron has, so that it is alone in its chunk.
    """
    flat, tiny = codes.size - 2, codes.size - 1
    chosen = [np.flatnonzero(codes[:flat] == code)[:3] for code in np.unique(codes[:flat]) if code != 27]
    chosen = np.concatenate([*chosen, [flat, tiny]]).astype(np.int64)
    few_codes = codes[chosen]
    few_codes[-2] = 27
    return chosen, few_codes


def write_case(root: Path, variant: str) -> Path:
    """``<root>/<case>/`` with the mesh and the endocardial surfaces of the atria."""
    case_dir = root / CASES[variant]
    case_dir.mkdir(parents=True, exist_ok=True)
    points, elements, tags = mesh(variant)
    lines = [f"{len(points)}\n"] + [f"{x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in points]
    (case_dir / f"{MESH}.pts").write_text("".join(lines))
    lines = [f"{len(elements)}\n"]
    lines += [f"Tt {a} {b} {c} {d} {t}\n" for (a, b, c, d), t in zip(elements, tags, strict=True)]
    (case_dir / f"{MESH}.elem").write_text("".join(lines))
    for name, tag in (("LA", 3), ("RA", 4)):
        if name == "LA" and variant == "b":
            continue
        triangles = elements[tags == tag][::5, :3]
        lines = [f"{len(triangles)}\n"] + [f"Tr {a} {b} {c}\n" for a, b, c in triangles]
        (case_dir / f"{name}_endo.surf").write_text("".join(lines))
    return case_dir


def write_dataset_info(root: Path) -> None:
    """``dataset_info.csv`` with ``SYNA`` and a case that is not processed."""
    header = "Case,ID,Translation_case,Status,Sex,Age,Vol_LV,Vol_RV,Vol_LA,Vol_RA,"
    header += "delta_Vol_LV,delta_Vol_RV,delta_Vol_LA,delta_Vol_RA,Exclude_for_now\n"
    rows = [
        "SYNA,SYNA,FC1,C,F,53,122.903,176.17,106.561,166.689,21.966,15.165,11.4763,10.735,0\n",
        "OTHER,OTHER,FHF2,WQRS,M,67,141.956,121.471,77.4605,85.9565,24.717,6.001,10.0978,3.7332,0\n",
    ]
    (root / "dataset_info.csv").write_text(header + "".join(rows))


def write_meshes(root: Path) -> list[Path]:
    """The cases ``a`` and ``b`` and ``dataset_info.csv`` under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    write_dataset_info(root)
    return [write_case(root, variant) for variant in ("a", "b")]


def write_malformed(root: Path) -> dict[str, Path]:
    """Mesh files that the readers refuse, and a mesh with a tag that HD50 does not have."""
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "points_count": ("short.pts", "5\n0 0 0\n1000 0 0\n0 1000 0\n0 0 1000\n"),
        "elements_count": ("short.elem", "3\nTt 0 1 2 3 1\nTt 0 1 2 3 2\n"),
        "element_kind": ("triangles.elem", "2\nTr 0 1 2 3 1\nTr 0 1 2 3 2\n"),
    }
    paths = {}
    for key, (name, text) in files.items():
        paths[key] = root / name
        paths[key].write_text(text)
    case_dir = root / "TAG31"
    case_dir.mkdir(exist_ok=True)
    (case_dir / f"{MESH}.pts").write_text("4\n0 0 0\n1000 0 0\n0 1000 0\n0 0 1000\n")
    (case_dir / f"{MESH}.elem").write_text("2\nTt 0 1 2 3 3\nTt 0 1 2 3 31\n")
    paths["unknown_tag"] = case_dir
    return paths


_MISSING = ("tags_lvrv.json", "LA_endo.surf", "mechanics/ra_endo.vol.dat")  # not in alphabetical order


def write_zips(directory: Path, count: int = 50) -> None:
    """``count`` zip files of a record (``Z00.zip`` ...) with tiny members, and the files beside them.

    ``Z07`` misses three files, ``Z03`` has a member that is not copied; ``dataset_info.csv`` and ``record.json`` are
    there, ``manifest.tsv`` is not, and ``urls.txt`` is not copied.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for number in range(count):
        case = f"Z{number:02d}"
        with zipfile.ZipFile(directory / f"{case}.zip", "w") as archive:
            for k, name in enumerate(ZIP_MEMBERS):
                if number == 7 and name in _MISSING:
                    continue
                archive.writestr(f"{case}/{name}", f"{case} {name}\n" * (k + number % 3 + 1))
            if number == 3:
                archive.writestr(f"{case}/other/notes.txt", "not copied\n")
    (directory / "dataset_info.csv").write_text("Case,Status\nZ00,C\n")
    (directory / "record.json").write_text('{"id": 0}\n')
    (directory / "urls.txt").write_text("not copied\n")


def wall_pieces() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Tetrahedra (as node quadruples), their codes after the split, volumes and the node count, for the islands.

    ``moves``: an LA island that touches the RA wall's own tag; an LA island of two tetrahedra that touches the RA
    half of the bundle; a loose LA island; an RA island that touches the LA half; an LA island that touches only an
    RA island.  ``none``: the walls without bundle.  ``la_only``: no RA wall at all.
    """
    moves = [
        ([0, 1, 2, 3], 3),  # LA wall
        ([3, 4, 5, 6], 26),  # its half of the bundle
        ([10, 11, 12, 13], 4),  # RA wall
        ([13, 14, 15, 16], 30),  # its half of the bundle
        ([20, 21, 22, 10], 26),  # touches the RA wall
        ([23, 24, 25, 16], 26),  # touches the RA half ...
        ([25, 26, 27, 28], 26),  # ... through the tetrahedron before
        ([30, 31, 32, 33], 26),  # loose
        ([40, 41, 42, 5], 30),  # touches the LA half
        ([50, 51, 52, 53], 26),  # touches only the next one, an RA island
        ([53, 54, 55, 56], 30),
    ]
    none = [([0, 1, 2, 3], 3), ([3, 4, 5, 6], 3), ([10, 11, 12, 13], 4)]
    la_only = [([0, 1, 2, 3], 3), ([3, 4, 5, 6], 26), ([7, 8, 9, 10], 26)]
    pieces = {}
    for name, tetrahedra in (("moves", moves), ("none", none), ("la_only", la_only)):
        cells = np.array([nodes for nodes, _ in tetrahedra], dtype=np.int64)
        codes = np.array([code for _, code in tetrahedra], dtype=np.int32)
        volumes = 0.37 * np.arange(1, len(tetrahedra) + 1, dtype=np.float64) + 0.01
        pieces[name] = (cells, codes, volumes, 60)
    return pieces


def lattice_tetrahedra() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tetrahedra whose corners are voxel centres, in grid index units, with their codes.

    Eight cubes of four voxels, each cut into six tetrahedra; voxel centres lie on their faces, edges and corners,
    where the tolerance of the barycentric test and the order of the codes decide.
    """
    node_of: dict[tuple[int, int, int], int] = {}
    cells = []
    for cube in itertools.product(range(2), repeat=3):
        for order in itertools.permutations(range(3)):
            corner = list(cube)
            corners = [tuple(corner)]
            for axis in order:
                corner = corner.copy()
                corner[axis] += 1
                corners.append(tuple(corner))
            cells.append([node_of.setdefault(c, len(node_of)) for c in corners])
    points = 100.0 + 4.0 * np.array(list(node_of), dtype=np.float64)
    codes = np.resize(np.array([1, 3, 26, 30, 27, 29, 2, 4, 25], dtype=np.int32), len(cells))
    return points, np.array(cells, dtype=np.int64), codes


def tie_centres() -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedron centres and tags: a bundle tetrahedron as near to the LA wall as to the RA wall, and two others."""
    centres = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    return centres, np.array([3, 4, 26, 26, 26], dtype=np.int32)


def _hollow(labels: np.ndarray, first: int, last: int, code: int, face_codes: dict[int, int] | None = None) -> None:
    """A hollow box from ``first`` to ``last`` along x, over the whole of y and z, with walls of ``code``."""
    labels[first : last + 1] = code
    for axis_side, face_code in (face_codes or {}).items():  # 0: the y = 0 face, 1: the z = 0 face
        if axis_side == 0:
            labels[first + 1 : last, 0, 1:-1] = face_code
        else:
            labels[first + 1 : last, 1:-1, 0] = face_code
    labels[first + 1 : last, 1:-1, 1:-1] = 0


def label_maps() -> dict[str, np.ndarray]:
    """Small maps of codes for the blood pools.

    ``walls``: the largest hole is lined by the RA wall, the next ones by the LV (and FEC_LV), the RV (with an LA
    face) and the LA; a fifth, small hole.  ``tie``: four holes of the same size lined by a valve plane, so that every
    naming scores 0.  ``three``: three holes.
    """
    walls = np.zeros((72, 16, 16), dtype=np.int16)
    _hollow(walls, 0, 17, 4)
    _hollow(walls, 18, 33, 1, {0: 25})
    _hollow(walls, 34, 47, 2, {1: 3})
    _hollow(walls, 48, 59, 3)
    _hollow(walls, 62, 66, 27)
    tie = np.zeros((48, 12, 12), dtype=np.int16)
    for start in (0, 12, 24, 36):
        _hollow(tie, start, start + 10, 9)
    three = np.zeros((36, 12, 12), dtype=np.int16)
    for start in (0, 12, 24):
        _hollow(three, start, start + 10, 1)
    return {"walls": walls, "tie": tie, "three": three}
