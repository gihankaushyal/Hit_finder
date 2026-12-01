"""Stage 2 crop-arm configs: each differs from its full-jitter parent only in the two crop
switches and the run suffix (docs/superpowers/specs/2026-11-25-stage2-jitter-vs-inframe-design.md).
"""

from pathlib import Path

import pytest
import yaml

from src.training.lodo import check_crop_options

ROOT = Path(__file__).resolve().parents[1]
SUP = "configs/supervised/"
SSL = "configs/ssl/"

# (full-jitter parent, new variant, positive_jitter, crop_within_frame, run_suffix in the YAML).
# A suffix of None means the arm is run with --run-suffix on the command line (ViT scripts).
ARMS = [
    (
        SUP + "resnet18_asymmetric_jitter.yaml",
        SUP + "resnet18_asymmetric_jitteronly.yaml",
        "uniform",
        False,
        "-jitteronly",
    ),
    (
        SUP + "resnet18_asymmetric_jitter.yaml",
        SUP + "resnet18_asymmetric_inframe.yaml",
        "none",
        True,
        "-inframe",
    ),
    (
        SSL + "mae_finetune_jitter.yaml",
        SSL + "mae_finetune_jitteronly.yaml",
        "uniform",
        False,
        None,
    ),
    (
        SSL + "mae_finetune_jitter.yaml",
        SSL + "mae_finetune_inframe.yaml",
        "none",
        True,
        None,
    ),
    (
        SSL + "mae_finetune_careful_jitter.yaml",
        SSL + "mae_finetune_careful_jitteronly.yaml",
        "uniform",
        False,
        None,
    ),
    (
        SSL + "mae_finetune_careful_jitter.yaml",
        SSL + "mae_finetune_careful_inframe.yaml",
        "none",
        True,
        None,
    ),
]


def _load(rel: str) -> dict:
    with open(ROOT / rel) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("parent,variant,jitter,within,suffix", ARMS)
def test_variant_differs_from_full_jitter_only_in_crop_switches(
    parent, variant, jitter, within, suffix
):
    p, v = _load(parent), _load(variant)
    assert v["asymmetric"]["positive_jitter"] == jitter
    assert v["asymmetric"]["crop_within_frame"] is within
    assert v["asymmetric"]["jitter_edge_pad"] == p["asymmetric"]["jitter_edge_pad"]
    if suffix is None:
        assert "run_suffix" not in v.get("wandb", {})
    else:
        assert v["wandb"]["run_suffix"] == suffix
        check_crop_options(v)  # the guard accepts it: suffix set, values valid
    for cfg in (p, v):
        cfg["asymmetric"].pop("positive_jitter")
        cfg["asymmetric"].pop("crop_within_frame")
        cfg.get("wandb", {}).pop("run_suffix", None)
    assert p == v


def test_resnet_suffixes_do_not_collide_with_existing_arms():
    # read the suffixes from the files, so the test fails while the configs are missing
    suffixes = [
        _load(path)["wandb"]["run_suffix"]
        for path in [SUP + "resnet18_asymmetric_jitter.yaml"]
        + [a[1] for a in ARMS if a[4] is not None]
    ]
    assert len(set(suffixes)) == len(suffixes)
    assert set(suffixes) == {"-jitter", "-jitteronly", "-inframe"}
