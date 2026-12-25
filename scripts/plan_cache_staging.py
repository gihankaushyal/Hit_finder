#!/usr/bin/env python
"""DEPRECATED: per-fold staging plan for the old /tmp NVMe tier.

The whole cache is now copied once by scripts/sync_frame_cache.sh, so there is
nothing to plan and running this refuses. `staging_order` stays for its test.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.benchmark import SPLIT_TRAIN, SPLIT_VAL  # noqa: E402

# Read-frequency order: every-epoch splits only, largest consumer first.
STAGING_PRIORITY = (SPLIT_TRAIN, SPLIT_VAL)


def staging_order(
    split_artifact: dict, session_map: dict[str, Path]
) -> list[tuple[str, str]]:
    """Return (detector_dir_name, cxi_stem) pairs in staging priority order."""
    order: list[tuple[str, str]] = []
    for split in STAGING_PRIORITY:
        ids = sorted(sid for sid, s in split_artifact["splits"].items() if s == split)
        for sid in ids:
            path = Path(session_map[sid])
            order.append((path.parent.name, path.stem))
    return order


def main() -> None:
    raise SystemExit(
        "DEPRECATED: plan_cache_staging.py planned the per-fold /tmp staging, which "
        "training jobs never saw.\nUse instead: sbatch scripts/sync_frame_cache.sh"
    )


if __name__ == "__main__":
    main()
