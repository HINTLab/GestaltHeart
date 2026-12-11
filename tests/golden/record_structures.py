#!/usr/bin/env python3
"""Record the structure tables of the reference code.

    python tests/golden/record_structures.py --reference <checkout of the tag `reference`> [--out <directory>]

The reference keeps these tables in two places, ``ontology.py`` (preprocessing) and ``generative/source_masks.py``
(Stage 2, keyed by the integer id of the dataset).  Both are recorded; ``test_golden_structures.py`` compares
``gestaltheart.structures`` with both.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before torch is imported

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart import ontology
    from gestaltheart.generative import source_masks
    from gestaltheart.generative.data.latent_cache import SOURCE_NAMES

    if not Path(ontology.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {ontology.__file__}, not from {reference}")

    def as_lists(table: dict) -> dict:
        return {str(parent): list(parts) for parent, parts in table.items()}

    structures_of_layout = source_masks.fine_class_ids(ontology.ALL_CLASS_IDS)
    datasets = {}
    for index, key in enumerate(SOURCE_NAMES):
        policy = ontology.SOURCE_POLICIES[key]
        datasets[key] = {
            "annotated": list(policy.visible_class_ids),
            "parents": list(policy.aux_class_ids),
            "slots": list(policy.loss_class_ids),
            "derived_parents": as_lists(ontology.DERIVED_PARENT_CLASSES.get(key, {})),
            "slots_in_stage2": list(source_masks.EXPECTED_SOURCE_CLASS_IDS_MM[index]),
            "derived_parents_in_stage2": as_lists(source_masks.DERIVED_PARENTS_MM.get(index, {})),
            "missing": list(
                source_masks.protocol_missing_fine_classes(
                    index, source_masks.EXPECTED_SOURCE_CLASS_IDS_MM, structures_of_layout
                )
            ),
        }
    content = {
        "names": {str(slot_id): ontology.PHASE4_CLASS_NAMES[slot_id] for slot_id in ontology.ALL_CLASS_IDS},
        "slot_ids": list(ontology.ALL_CLASS_IDS),
        "structure_ids": list(ontology.FINE_CLASS_IDS),
        "structure_ids_in_stage2": list(structures_of_layout),
        "parent_ids": list(ontology.AUX_CLASS_IDS),
        "imaging_structure_ids": list(source_masks.DEPLOYMENT_FINE_CLASS_IDS),
        "hd50_only_structure_ids": list(ontology.HD50_CLASS_IDS),
        "dataset_keys": list(SOURCE_NAMES),
        "datasets": datasets,
    }
    print(golden.save_json("structures", content, args.out))


if __name__ == "__main__":
    main()
