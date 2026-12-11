"""The donors of the condition swap, and the paired summary of matched against swapped conditions (Supp. D.6).

A completion is run twice with the same target and noise: with the conditions of its own case (matched) and with
those of a donor (swapped), and both are scored against the reference of the case.  The donor of a case comes from
the same dataset and has the same condition slots, so that only the content of the conditions changes, and the
assignment is fixed by a seed and the case list before any outcome is read.  A case alone in its stratum has no
donor and is left out.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from gestaltheart.evaluation.metrics import paired_bootstrap_ci

SEED = 42
PROTOCOL = "phase4_E_condition_shuffle_v1"  # recorded in the assignment and its lock


def mask_key(mask: Sequence[bool]) -> str:
    return "".join("1" if bool(v) else "0" for v in mask)


def _digest(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def donor_assignment(records: Sequence[Mapping[str, Any]], seed: int = SEED) -> dict[str, Any]:
    """The donor of every case.

    ``records`` have ``case_name``, ``source`` (its dataset) and ``visible_mask`` (its condition slots, as bools).
    The donor is drawn by a hash of the seed and the case among the other cases of the same dataset and mask.
    Returns ``rows`` (case, donor, stratum, ...), ``unpaired`` and ``lock_sha256``, a hash of the whole assignment.
    """
    strata: dict[str, tuple[str, str]] = {}
    members: dict[tuple[str, str], list[str]] = {}
    for record in records:
        key = (str(record.get("source", "")), mask_key(record["visible_mask"]))
        strata[str(record["case_name"])] = key
        members.setdefault(key, []).append(str(record["case_name"]))
    rows, unpaired = [], []
    for record in records:
        name = str(record["case_name"])
        pool = sorted(set(members[strata[name]]) - {name})
        if not pool:
            unpaired.append({"case_name": name, "reason": "no eligible donor in its stratum"})
            continue
        rows.append(
            {
                "case_name": name,
                "donor_case": pool[_digest(seed, name) % len(pool)],
                "stratum": "|".join(strata[name]),
                "source": str(record.get("source", "")),
                "visible_mask": mask_key(record["visible_mask"]),
            }
        )
    assignment = {
        "protocol": PROTOCOL,
        "donor_policy": "same_source_same_mask",
        "seed": int(seed),
        "n_paired": len(rows),
        "n_unpaired": len(unpaired),
        "rows": rows,
        "unpaired": unpaired,
    }
    text = json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assignment["lock_sha256"] = hashlib.sha256(text).hexdigest()
    return assignment


def matched_versus_swapped(
    rows: Sequence[Mapping[str, Any]], *, metric: str = "iou", seed: int = SEED, draws: int = 5000
) -> dict[str, Any]:
    """Matched minus swapped score per request: mean and bootstrap interval overall, per structure and dataset.

    ``condition_sensitivity`` is the share of requests whose score changed; only a positive difference says that
    the conditions of the case help (``verdict``).
    """
    differences: list[float | None] = []
    changed = comparable = 0
    per_structure: dict[int, list[float]] = {}
    per_dataset: dict[str, list[float]] = {}
    for row in rows:
        matched, swapped = row.get(f"matched_{metric}"), row.get(f"shuffled_{metric}")
        if matched is None or swapped is None:
            differences.append(None)
            continue
        delta = float(matched) - float(swapped)
        differences.append(delta)
        comparable += 1
        changed += abs(delta) > 1e-9
        per_structure.setdefault(int(row["target_class_id"]), []).append(delta)
        per_dataset.setdefault(str(row.get("source", "")), []).append(delta)
    overall = paired_bootstrap_ci(differences, seed=seed, draws=draws)
    verdict = "insufficient_cases"
    if overall["n_cases"] >= 2 and overall["significant"] is not None:
        if overall["significant"] and (overall["mean"] or 0.0) > 0:
            verdict = "condition_useful"
        elif changed == 0:
            verdict = "condition_ignored"
        else:
            verdict = "condition_sensitive_but_not_useful"
    return {
        "metric": metric,
        "overall": overall,
        "n_comparable": comparable,
        "condition_sensitivity": float(changed / comparable) if comparable else None,
        "verdict": verdict,
        "per_class": {str(k): paired_bootstrap_ci(v, seed=seed, draws=draws) for k, v in sorted(per_structure.items())},
        "per_source": {k: paired_bootstrap_ci(v, seed=seed, draws=draws) for k, v in sorted(per_dataset.items())},
    }
