"""pair_metrics of scripts/diagnose_crop_shortcut.py: AP and AUC, or None with a warning."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "diagnose_crop_shortcut",
    Path(__file__).resolve().parents[1] / "scripts" / "diagnose_crop_shortcut.py",
)
dcs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dcs)


def test_pair_metrics_of_separable_scores():
    m = dcs.pair_metrics(np.array([0.9, 0.8]), np.array([0.2, 0.1, 0.1]))
    assert m["ap"] == pytest.approx(1.0) and m["auc"] == pytest.approx(1.0)
    assert (m["n_pos"], m["n_neg"]) == (2, 3)


@pytest.mark.parametrize("pos, neg", [([], [0.1]), ([0.9], [])])
def test_pair_metrics_of_an_empty_group_is_none(pos, neg):
    assert dcs.pair_metrics(np.array(pos), np.array(neg)) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_pair_metrics_with_a_non_finite_score_is_none_and_says_so(bad, capsys):
    assert dcs.pair_metrics(np.array([0.9, bad]), np.array([0.1, 0.2]), "g1") is None
    err = capsys.readouterr().err
    assert "1 non-finite crop score" in err and "'g1'" in err
