"""The 29 structures of GestaltHeart, the two auxiliary parents, and the structures that each dataset annotates.

Every structure has a slot.  Its id, 1 to 31, is its position in the point files, in the latents and in the
generative model (slot index = id - 1), so the ids are fixed by the data and by the released weights.

    1 to 13     structures from imaging
    14, 15      auxiliary parents, the heart and the aorta: coarse labels that overlap their parts.  They are
                trained and sampled, but they are not among the 29 structures and are not reported as results.
    16 to 31    structures that only the HD50 meshes annotate: walls, valve planes, orifice caps, wall stumps

Every structure is annotated by at least one dataset and none by all four (Supp. A.2); ``DATASETS`` lists what
each dataset provides.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

NUM_SLOTS = 31
SLOT_IDS: tuple[int, ...] = tuple(range(1, NUM_SLOTS + 1))

HEART = 14
AORTA = 15
PARENT_IDS: tuple[int, ...] = (HEART, AORTA)
IMAGING_STRUCTURE_IDS: tuple[int, ...] = tuple(range(1, 14))
HD50_ONLY_STRUCTURE_IDS: tuple[int, ...] = tuple(range(16, NUM_SLOTS + 1))
STRUCTURE_IDS: tuple[int, ...] = IMAGING_STRUCTURE_IDS + HD50_ONLY_STRUCTURE_IDS  # the 29 structures

# id: (name, full name).  The names are those of the data products: they appear in the metadata of every case.
_TABLE: dict[int, tuple[str, str]] = {
    1: ("SVC", "superior vena cava"),
    2: ("IVC", "inferior vena cava"),
    3: ("RA", "right atrium"),
    4: ("RV", "right ventricle"),
    5: ("PA", "pulmonary artery"),
    6: ("PV", "pulmonary veins"),
    7: ("LA", "left atrium"),
    8: ("LAA", "left atrial appendage"),
    9: ("LV", "left ventricle"),
    10: ("Myo", "left ventricular myocardium"),
    11: ("AscAo", "ascending aorta"),
    12: ("DescAo", "descending aorta"),
    13: ("Coronary", "coronary arteries"),
    14: ("Heart", "heart (auxiliary parent)"),
    15: ("Aorta", "aorta (auxiliary parent)"),
    16: ("RVWall", "right ventricular free wall"),
    17: ("LAWall", "left atrial wall"),
    18: ("RAWall", "right atrial wall"),
    19: ("MitralValvePlane", "mitral valve plane"),
    20: ("TricuspidValvePlane", "tricuspid valve plane"),
    21: ("AorticValvePlane", "aortic valve plane"),
    22: ("LSPVOrificeCap", "left superior pulmonary vein orifice cap"),
    23: ("LIPVOrificeCap", "left inferior pulmonary vein orifice cap"),
    24: ("RSPVOrificeCap", "right superior pulmonary vein orifice cap"),
    25: ("RIPVOrificeCap", "right inferior pulmonary vein orifice cap"),
    26: ("AortaWallStump", "aortic wall stump"),
    27: ("PulmonaryArteryWallStump", "pulmonary artery wall stump"),
    28: ("PulmonaryValvePlane", "pulmonary valve plane"),
    29: ("SVCOrificeCap", "superior vena cava orifice cap"),
    30: ("IVCOrificeCap", "inferior vena cava orifice cap"),
    31: ("LAAOrificeCap", "left atrial appendage orifice cap"),
}
NAMES: dict[int, str] = {slot_id: names[0] for slot_id, names in _TABLE.items()}
FULL_NAMES: dict[int, str] = {slot_id: names[1] for slot_id, names in _TABLE.items()}

# The six structures whose union, after a closing, is the derived heart of ImageCAS and WHS3D.
_HEART_PARTS: tuple[int, ...] = (3, 4, 5, 7, 9, 10)


@dataclass(frozen=True)
class Dataset:
    """What one dataset provides.

    The position of a dataset in ``DATASETS`` is its integer id in the latents and in the generative model.
    """

    # Name of the dataset in case names, metadata and split files.
    key: str
    # Name of the dataset in the paper.
    name: str
    # The structures it annotates, out of the 29.
    annotated: tuple[int, ...]
    # The auxiliary parents its cases carry, annotated or derived.
    parents: tuple[int, ...] = ()
    # The parents that are not annotated but built from annotated parts: parent -> its parts.
    derived_parents: Mapping[int, tuple[int, ...]] = field(default_factory=dict)

    @property
    def slots(self) -> tuple[int, ...]:
        """Every slot a case of this dataset can fill: its annotated structures and its parents."""
        return tuple(sorted(self.annotated + self.parents))

    @property
    def missing(self) -> tuple[int, ...]:
        """The structures it does not annotate: what completion adds to its cases."""
        return tuple(i for i in STRUCTURE_IDS if i not in self.annotated)


DATASETS: tuple[Dataset, ...] = (
    Dataset(
        key="imagecas",
        name="ImageCAS",
        annotated=(3, 4, 5, 6, 7, 8, 9, 10, 13),
        parents=(HEART, AORTA),
        derived_parents={HEART: _HEART_PARTS},
    ),
    Dataset(
        key="whs3d",
        name="WHS3D",
        annotated=(3, 4, 5, 7, 9, 10, 11, 12),
        parents=(HEART, AORTA),
        derived_parents={HEART: _HEART_PARTS, AORTA: (11, 12)},
    ),
    Dataset(
        key="totalseg",
        name="TotalSeg",
        annotated=(1, 2, 6, 8),
        parents=(HEART, AORTA),
    ),
    # HD50: Myo and the 16 mesh-only structures are regions of the meshes; the RV and LV blood pools are filled
    # from the mesh.  Its cases carry no parent.
    Dataset(
        key="zenodo_hd",
        name="HD50",
        annotated=(4, 9, 10) + HD50_ONLY_STRUCTURE_IDS,
    ),
)
DATASET_KEYS: tuple[str, ...] = tuple(d.key for d in DATASETS)


def dataset(key: str) -> Dataset:
    """The dataset with this key."""
    for candidate in DATASETS:
        if candidate.key == str(key).lower():
            return candidate
    raise KeyError(f"unknown dataset {key!r}; the datasets are {DATASET_KEYS}")
