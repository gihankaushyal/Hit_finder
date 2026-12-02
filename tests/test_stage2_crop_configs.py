"""Stage 2 crop-arm configs: each differs from its full-jitter parent only in the two crop
switches and the run suffix. Stage 2 separates the two things the jitter arm changed at once
(positives shifted off-centre; crops kept inside the frame).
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


# The ViT scripts take the suffix from --run-suffix; train_ssl_finetune sets it as
# cfg["wandb"]["run_suffix"] = f"-{suffix}" before calling check_crop_options.
VIT_CLI_SUFFIX = {
    SSL + "mae_finetune_jitter.yaml": "jitter",
    SSL + "mae_finetune_jitteronly.yaml": "jitteronly",
    SSL + "mae_finetune_inframe.yaml": "inframe",
    SSL + "mae_finetune_careful_jitter.yaml": "careful-jitter",
    SSL + "mae_finetune_careful_jitteronly.yaml": "careful-jitteronly",
    SSL + "mae_finetune_careful_inframe.yaml": "careful-inframe",
}
TYPED_SUFFIXES = sorted(set(VIT_CLI_SUFFIX.values()) | {"careful", "lpft-jitter"})


@pytest.mark.parametrize("config,right", VIT_CLI_SUFFIX.items())
def test_vit_arm_takes_only_a_suffix_that_names_it(config, right):
    for typed in TYPED_SUFFIXES:
        cfg = _load(config)
        cfg.setdefault("wandb", {})["run_suffix"] = f"-{typed}"
        if typed.split("-")[-1] == right.split("-")[-1]:
            check_crop_options(cfg)
        else:
            with pytest.raises(ValueError, match="must end in"):
                check_crop_options(cfg)


def test_arm_suffix_alphabet_matches_the_vit_cli_alphabet():
    """lodo._ARM_SUFFIX_FORM and train_ssl_finetune.RUN_SUFFIX_RE are two regexes for one rule.

    They must agree on which characters a suffix word may hold, or a suffix the ViT CLI accepts
    would be refused later by the guard (or the reverse) for a reason nobody can see.
    """
    import string

    from src.training.lodo import _ARM_SUFFIX_FORM
    from src.training.train_ssl_finetune import RUN_SUFFIX_RE

    for c in string.printable.replace("\n", "") + "é\n":
        cli = RUN_SUFFIX_RE.fullmatch(f"a{c}b") is not None
        guard = _ARM_SUFFIX_FORM.fullmatch(f"-a{c}b") is not None
        assert cli == guard, f"alphabets disagree on {c!r}: cli={cli} guard={guard}"
    # the guard is deliberately stricter about structure: no empty words
    for odd in ("a--b", "a-"):
        assert RUN_SUFFIX_RE.fullmatch(odd) is not None  # the CLI lets these through
        assert _ARM_SUFFIX_FORM.fullmatch(f"-{odd}") is None  # the guard does not
