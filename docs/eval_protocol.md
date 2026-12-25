# Cross-Detector Leave-One-Detector-Out Benchmark Protocol

**Version:** 2.8 — tie-aware AP and AUC stored in the result files (`ap_tieaware`, `auc_tieaware`) and filled in by the aggregator for older runs (2026-12-24); 2.7 — the stored AP is tie-optimistic (tie-aware AP and the saved score files named), the arm-suffix guard, the score-file pairing order (2026-12-23); 2.6 — doc corrections: which configs carry a `benchmark:` block (2026-12-09); 2.5 — non-finite scores (2026-12-03); 2.4 — recall at fixed FPR and per-frame score files (2026-11-21); 2.3 Phase 5 update (2026-11-11); originally 1.0, Phase 1 finalization
**Original design:** `docs/superpowers/plans/2026-05-13-benchmark-protocol.md` (the design spec file is no longer in the repo)
**Implementation:** `src/evaluation/benchmark.py` (splits, patch aggregation, metrics), `src/training/lodo.py` (fold loop, sessions), `src/training/inference_results.py` (result files)

---

## Overview

This protocol defines how the SFX hitfinder is assessed for detector-agnostic
generalization. The structure is Leave-One-Detector-Out (LODO): train on three
detector types, test on the fourth, repeated for all four detectors. Both model
tracks (Track 1 supervised ResNet18, Track 2 MAE ViT-S/16 fine-tune and linear
probe) are evaluated with the identical protocol below.

Two variants are defined:

| Variant | Description | Status |
|---------|-------------|--------|
| **Strict LODO** | Held-out detector contributes zero frames to any training step, including MAE pretraining (`--fold N` excludes fold N's test detector) | **Implemented — all results to date** |
| **Semi-supervised LODO** | Held-out detector unlabeled frames added to MAE pretraining only; labels and test frames remain held out | **Not implemented** — `build_session_stratified_split(variant="semi_supervised_lodo")` raises `NotImplementedError` |

If implemented, the comparison between variants would test whether unlabeled
target-domain exposure during SSL pretraining improves cross-detector transfer.

---

## The Four Folds

| Fold | Test Detector | Train Detectors | Facility separation |
|------|--------------|----------------|---------------------|
| 1 | AGIPD | JUNGFRAU 4M, ePix10k, Eiger4M | EuXFEL vs LCLS + Synchrotron |
| 2 | JUNGFRAU 4M | AGIPD, ePix10k, Eiger4M | LCLS-CXI vs EuXFEL + LCLS + Synchrotron |
| 3 | ePix10k | AGIPD, JUNGFRAU 4M, Eiger4M | LCLS vs EuXFEL + LCLS-CXI + Synchrotron |
| 4 | Eiger4M | AGIPD, JUNGFRAU 4M, ePix10k | Synchrotron/SSX vs EuXFEL + LCLS |

Facility-level separation is the primary guarantee of clean splits. JUNGFRAU 4M
and ePix10k share LCLS but run in separate beamtimes with independent samples.

---

## Data Split Construction

Within the three training detectors, sessions are split **80 / 10 / 10**
(train / val / in-domain test). Splits happen at the **session level** — all
frames from one beamtime run stay together.

In the Resonet production data a session is one CXI file, identified as
`<detector>_<file stem>` (e.g. `AGIPD_compressed0`) by `build_sessions()` in
`src/training/lodo.py`; its frame count is read from `entry_1/labels/hit`.

**Algorithm (implemented in `build_session_stratified_split`):**

1. Mark all held-out detector sessions as `cross_detector_eval`
2. Sort remaining sessions by frame count (descending)
3. Greedily assign each session to the bucket most below its target proportion

**Reproducibility:** the assignment is fully deterministic from the sorted
session order. `benchmark.split_seed` (42) and `benchmark.split_ratios`
(`[0.80, 0.10, 0.10]`) live in `configs/base.yaml`, but the `seed` argument of
`build_session_stratified_split` is accepted for API compatibility and has no
effect. Each fold's artifact is written to
`checkpoints/asymmetric_splits/fold_<N>.json` when a run starts (not committed;
`data/splits/` is empty).

---

## Metrics

### Primary: Average Precision (AP)

Area under the precision-recall curve. Threshold-independent and robust to
class imbalance. SFX hit rates can be as low as 5%.

### Secondary (reported, not used for pass/fail)

| Metric | Purpose |
|--------|---------|
| AUC-ROC | Ranking quality, full threshold range |
| F1 at optimal threshold | Single operating-point summary; the F1-maximizing threshold over all unique scores **of the evaluated split itself** is returned with it (`threshold`). This is an optimistic, best-case operating point (on `cross`, it uses the held-out detector's labels); AP and AUC-ROC do not depend on a threshold |

`run_on_loader` returns four values: `ap`, `auc_roc`, `f1` and `threshold`.
`run_patch_agg` returns those four; with `return_test_metrics=True` (the two test
evaluations of each fold) it also returns `ap_tieaware`, `auc_tieaware` and the
recall-at-fixed-FPR keys below.
`run_patch_agg(..., return_breakdown=True)` (used when
`training.log_val_breakdown` is set) adds `pos_zero_vote_frac`, `neg_any_vote_frac`,
`ap_max`, `auc_max`, `ap_vote_tieaware`, `auc_vote_tieaware`, `pos_vote_mean` and
`neg_max_mean`. Ties: `average_precision` orders tied scores by sample index and
`auc_roc` puts tied positives first, so the two can disagree on discrete vote scores;
`ap_max` / `auc_max` and the `*_tieaware` keys treat tied scores as one group. `auc_roc` always, and `average_precision` when the positives carry the higher index, favour positives within a tie, so the stored headline AP and AUC are tie-optimistic: in the ResNet18 and ViT fine-tune arms checked (4 folds x 3 seeds x 4 crop conditions) the stored AP is never below the tie-aware AP, and stored minus tie-aware, per run, averages 0.036 for the baseline (max 0.064), 0.0095 for `-jitter`, 0.0067 for `-jitteronly` and 0.0197 for `-inframe`; the careful fine-tune averages 0.035 (max 0.058) for the baseline, 0.0067 for `-careful-jitter`, 0.0079 for `-careful-jitteronly` and 0.0228 for `-careful-inframe`, and the probe 0.019 (max 0.033) for the baseline and 0.017 to 0.020 for the three crop conditions (stored never below tie-aware in these arms either). For reporting use the tie-aware values. Runs evaluated from 2026-12-24 store them as `ap_tieaware` / `auc_tieaware` (`average_precision_tieaware`, `auc_roc_tieaware` on the aggregation score; NaN with no frames or a non-finite score). For older runs `aggregate_lodo_results.py --metric ap_tieaware` computes them from the saved per-frame scores (`scores.npz`, or `scores.inference.npz` for runs re-scored with `scripts/submit_inference_grid.sh`, which leaves `results.json` unchanged; a value from the `--inference-only` side is used only if that was a `vote` pass that reproduced the `ap` in `results.json`). `ap`, `auc_roc` and checkpoint selection are not changed. Precision and recall at the deployable
`inference_threshold` are **not** computed by the current code.

### Recall at fixed FPR

`recall_at_fpr(y_true, y_score, target_fpr)` (`src/evaluation/metrics.py`) returns
(recall, achieved FPR) at the most permissive threshold whose FPR does not exceed the
target. Thresholds sit only between distinct scores, so a group of tied frames is
predicted all positive or all negative; the vote score moves in steps of
1/`n_patches`, so the achieved FPR is often well below the target and is reported with
the recall. If the top tie group alone exceeds the target, recall is 0.0 at FPR 0.0;
with no positives or no negatives both are NaN. As with `f1` / `threshold`, the
threshold comes from the evaluated split itself: this is a ranking metric like AP, not
a deployable operating point.

Targets are 10⁻³ and 10⁻² (`RECALL_FPR_TARGETS`). Per split, `run_patch_agg` reports
`recall_at_fpr_<t>` and `fpr_at_fpr_<t>` on the aggregation score (the headline; the
vote score whenever `aggregation: vote`, as in every current config, and the max-tile
score under `aggregation: max`) and `max_recall_at_fpr_<t>` / `max_fpr_at_fpr_<t>` on the max-tile score (a
diagnostic), for `<t>` in `1e-3`, `1e-2`, when called with `return_test_metrics=True` (the
two test evaluations only, which also get the per-frame scores; validation computes
neither). A score with a NaN or infinite value gets NaN for its recall keys and a
warning naming the sessions (`recall_at_fprs` itself raises), so one bad patch costs the
max-tile diagnostic, not the fold's results. They are written to the
test blocks of the result file and to W&B (`cross/…`, `in_domain/…`).

A NaN or infinite score has no place in a ranking, and AP, AUC and F1 used to place it
differently (first, last, never positive). `average_precision`, `auc_roc`,
`f1_at_optimal_threshold` and `recall_at_fprs` therefore raise `ValueError`. `run_patch_agg` and
`run_on_loader` catch it for the headline frame score: `ap`, `auc_roc`, `f1` and `threshold` are NaN and
a warning gives the count (and the sessions); the per-frame scores and the result file are still
written, so the frames can be found. Under `aggregation: vote` a NaN patch counts as no vote, so a
frame with some finite patches keeps a finite vote score; it makes only the max-tile score NaN (its recall
keys and the `ap_max` / `auc_max` breakdown entries, which warn). A frame whose patches are all
non-finite gets a NaN vote score, so a fully diverged model gives NaN headline keys (a visible `val_AP=nan` at
every validation epoch, and no `best.pt` through the improvement test) and not an all-zero vote that ties into
a number. `run_patch_agg` also warns once per call with the number of non-finite patch scores and of the
frames that hold them. In validation the same call runs every epoch from one line, and Python's default
warning filter prints an identical warning once per process: for a model that is only partly NaN the later
epochs show just the epoch line, whose `val_F1` stays finite.
A NaN validation F1 never wins `best.pt` through the improvement test and counts towards early
stopping. If every epoch is NaN, the existing final-epoch fallback writes `best.pt` with `val_f1` and
`inference_threshold` NaN, and the test step then uses the fixed 0.5 threshold (printed as option 2).

Whether 10⁻³ can be reported depends on the number of negatives per fold.
`scripts/recall_fpr_stability.py` bootstraps the saved per-frame scores (1,000
resamples, seed 0) with two resampling units, both by default (`--unit both`):
- **Frame:** all positives and all negatives drawn independently with replacement.
- **Session:** frames of one session (one CXI file; constraint 7) may not be
  independent, so each resample draws the split's S sessions with replacement, then
  the frames within each drawn session. A cross split has S = 5 sessions (10 for
  Jungfrau); an in-domain test split has 1 or 2. Recall's between-session spread rests
  on the sessions that hold positives, and the threshold's on those that hold
  negatives, so S here is the smaller of those two counts. A cluster bootstrap over so few units
  underestimates the variance by about (S−1)/S, and the between-session spread rests on
  S−1 degrees of freedom, so the session width is scaled by
  √(S/(S−1)) · t(S−1, 0.95) / z(0.95): 1.449 at S = 5, 1.175 at S = 10.

`--unit frame` runs the frame unit only (needed when a score file has no session ids).
At 500, 1,000, 2,000 and 5,000 negatives, n negatives are drawn with replacement from
the original negatives of the drawn units, frame by frame also in the session unit (so
those rows understate the session spread; only the full size decides); at the full
count the resample is used as drawn. Both targets are read from the same resamples. `--score` defaults to the
aggregation stored in the score file, which is the score behind the result file's
`recall_at_fpr_*`; an explicit `--score` that differs is listed. The script prints, per
run, the score file and score used and the numbers of positives, negatives,
sessions and sessions with each class; per (unit, target, size) the median and
90% interval of recall and the number of resamples with no positive or no negative
(left out of the quantiles); and each run's decision width.

Rule, at the full size: a run's decision width is the wider of the frame interval and
the scaled session interval. Report 10⁻³ if every run's decision width is below
`--max-width` (default 0.05); else 10⁻² if that holds; else report each figure with its
interval. A target also fails when no run has a defined width; when any run has fewer
than 10/target negatives (fewer than 10 expected false positives: recall there is
recall above the few highest negatives, which the bootstrap cannot resample beyond);
when any run has fewer than 5 sessions with positives or with negatives (`MIN_SESSIONS`; so every
in-domain split gives "interval"); or when the chance that a session resample holds one
class only is above 1% (the interval would describe only the resamples that drew both).
That chance is computed exactly from each session's class counts (a drawn session that
holds both classes can still draw no positive) and also counted among the full-size
resamples; either one above 1% fails the target. Runs whose split has one class only, runs whose chosen score has NaN or infinite
values (`nonfinite`), runs
without a score file, and score files that do not pair with the results file beside
them (a pass killed between the two writes, or a file that cannot be opened) are listed and left out. A pair is matched
by `evaluation_id` when both files carry one, which survives a copy that resets file
times; older files without it pair when the results file is at least as new (also when
no run is usable, in the exit message); the decision states how many runs have a
measured width. Per run directory the first usable pair wins: `scores.npz` with `results.json`, then `scores.inference.npz` with `results.inference.json`; `--split cross|in_domain` (default `cross`) selects the test set. The JSON output is strict (NaN written as
`null`).

All headline metrics are **frame-level**. Both are computed twice per fold: on
the held-out detector (`cross`) and on the test split of the training detectors
(`in_domain`, a sanity check that the model fits its training distribution).

### Aggregation

- Per-fold AP for all 4 folds
- **Mean AP +/- std** as headline number, where "std" is the **sample** standard
  deviation (n−1) over folds, as printed by `scripts/aggregate_lodo_results.py`
- `format_results_table(results, oracle_ap=...)` formats the table and supports an
  optional oracle comparison

### Baselines

| Baseline | Description | Status |
|----------|-------------|--------|
| Naive pipeline (random crops, frame-level labels) | Phase 4 comparison point | Reported — see [detailed_notes.md](detailed_notes.md) |
| Peakfinder8 | Threshold-based, current SFX standard | Used inside the pipeline as the label/centroid source; not scored as a standalone frame classifier |
| CrystFEL hit criterion | Bragg peak count threshold | Not run |
| Within-detector oracle | Trained and tested on same detector (upper bound) | Not run — the LODO scripts write only `cross` and `in_domain` blocks |

---

## Frame-level Evaluation

Frames are scored by tiling, not by a single crop (`run_patch_agg` in
`src/evaluation/benchmark.py`):

1. The full assembled frame is GCN-normalized (invalid pixels filled with 0).
2. It is tiled into 224 × 224 patches with `patch_stride` 224 (`patch_grid`), each patch is LCN-normalized with the valid-pixel mask and classified.
3. Patch scores are `softmax[:, 1]`. With `aggregation="vote"` (**the default and the only mode to use for new work**) the frame score is `hit_count / n_patches`, where a patch counts as a hit when its score is > 0.5. `"max"` (max patch score) is kept for backward compatibility. Any other value raises `ValueError`.
4. The deployable decision threshold is the F1-optimal threshold chosen on the **validation set** and stored as `inference_threshold` (0.5 if absent). The `f1` / `threshold` pair reported under `cross` and `in_domain` is instead the optimum on the evaluated split, as described under Metrics.

`min_hit_patches` (default 3) is accepted and recorded in result files but is
reserved: it does not currently change the frame score. The run configs
(every `configs/supervised/*.yaml` except `resnet18.yaml` and `resnet50.yaml`, and every
`configs/ssl/mae_finetune*.yaml`) set these in their
`benchmark:` block (`aggregation: vote`, `min_hit_patches: 3`, `patch_stride: 224`);
`configs/base.yaml` only holds the split settings there.

## Result Files and Re-evaluation

Each fold writes `checkpoints/<run-prefix>-fold<N>-seed<S>/results.json`:

| Field | Meaning |
|-------|---------|
| `fold_id`, `test_detector` | Fold identity |
| `evaluation_id` *(runs evaluated from 2026-11-24)* | Random id of this evaluation, also stored in the score file written with it |
| `inference_threshold` | Validation-set F1-optimal threshold (the deployable operating point) |
| `cross` / `in_domain` | `{ap, auc_roc, f1, threshold}`, `ap_tieaware` and `auc_tieaware` *(runs evaluated from 2026-12-24)* and the eight recall-at-fixed-FPR keys *(runs evaluated from 2026-11-21)* on the held-out detector / training-detector test split; `f1`, `threshold` and the recall thresholds are the optimum on that split itself |
| `training` *(newer runs)* | `configured_epochs`, `last_epoch`, `best_epoch`, `early_stopped` |
| `inference` *(inference-only passes)* | `aggregation`, `patch_stride`, `min_hit_patches`, `checkpoint_epoch`, `checkpoint_val_f1`, `training_check`, `evaluated_at` |

`--inference-only` (Track 1 `train_asymmetric` and SSL `train_ssl_finetune`,
fine-tune and probe) re-evaluates a finished run from its `best.pt` without
training. It writes `results.json` if the run has none, otherwise
`results.inference.json`, so the original training-time numbers are never
overwritten, and logs `inference/threshold` and
`inference/{in_domain,cross}/<metric>` to the W&B summary
(`src/training/inference_results.py`).

The test evaluation also writes the per-frame scores, before the result file:
`scores.npz` next to `results.json`, `scores.inference.npz` next to
`results.inference.json`. Keys are `<split>_<name>` for split `cross` / `in_domain`
and name `y_true` (int8), `vote` and `max` (float32, both computed whatever the
aggregation) and `session`, plus `aggregation` (the score the result file's
`recall_at_fpr_*` keys were computed on) and `evaluation_id` (the same value as in the
result file). Score and result files are written atomically (temporary
file, then rename). `--override-training` deletes both score files.

`python scripts/aggregate_lodo_results.py` collects finished folds into
per-variant tables, grouping runs by (prefix, suffix, seed) (interactive menu, `--select`, or `--run-prefix`, where a bare prefix means unsuffixed seed 42 and any other group is passed as the menu key `<prefix>-fold*-seed<S><suffix>`; `--pool-seeds` averages the seeds of each group per fold and mixes seed counts when only some folds were repeated). `--metric <key>` (for example `recall_at_fpr_1e-3`) tabulates that one key, cross and in-domain, instead of AP / AUC / F1; a `results.json` without the key takes it from `results.inference.json` (marked `*`), a fold with neither shows `n/a`, and an unknown key is rejected; `ap_tieaware` / `auc_tieaware` missing from `results.json` come from the first of the run's own `scores.npz`, the value stored in `results.inference.json`, and `scores.inference.npz`; a score file is used only if it carries the `evaluation_id` of its result file (or neither does) and reproduces that file's `ap` within 1e-9 (marked `^`), and anything from the `--inference-only` side also needs that pass to have used `vote` aggregation (`inference.aggregation` in its result file, `aggregation` in its score file) and its `ap` to equal the `ap` in `results.json`; a fold left without a source shows `n/a`; every file rejected on the way is warned about under the variant's table, and no file is rewritten; under `--pool-seeds` a fold averages the seeds that have the key (marked `+`, with the seed count), and the cross-variant summary gives the number of folds behind each mean.

## Run Identity

Every run uses a required, versioned `--run-name-prefix` (`src/training/run_naming.py`) and an optional run suffix that names a recipe variant (`--run-suffix` on `train_ssl_finetune.py`, `wandb.run_suffix` in the config for Track 1; `checkpoints/<prefix>-fold<N>-seed<S><suffix>/`; a run that sets `asymmetric.positive_jitter` or `crop_within_frame` must carry a suffix whose last word names the arm: `-jitter` (uniform jitter and in-frame cropping), `-jitteronly` (uniform jitter, crops may overlap the pad band) or `-inframe` (centred positives, crops inside the frame), optionally after a recipe word (`-careful-jitter`); a run with default crop options may not carry an arm word; enforced by `require_run_suffix_for_crop_options` and `CROP_ARM_SUFFIX_TOKENS` in `src/training/lodo.py`). `--seed S` (default 42) sets initialization, shuffle and the per-sample crop, jitter and augmentation draws, so repeats differ in all of them;
results from different generations (e.g. `resnet18-asymmetric` vs
`resnet18-asymmetric-v2`, `mae-vits16` vs `mae-vits16-v2`) must never be mixed in one
table. An existing checkpoint under the resolved name requires `--resume-training`
or `--override-training`; an override is applied at most once per SLURM job
(`override_marker.py`), and each override attempt (or fresh start with an id already in W&B) logs to a new W&B run id
(`wandb_identity.py`); `--resume-training` keeps the id.

## Training Knobs That Affect Comparability

- `asymmetric.hit_frac` (default 0.5, read in `lodo.py`; not an evaluation parameter) sets the hit/miss balance of training crops. `scripts/plot_hit_frac.py` plots the realized against the configured value from W&B.
- `asymmetric.positive_jitter` (`none` default, or `uniform`), `asymmetric.jitter_edge_pad` (32 px) and `asymmetric.crop_within_frame` (false) change the training crop distribution and are therefore comparability factors; a run that sets them carries a run suffix. The careful fine-tune recipe (`src/training/recipe.py`, `configs/ssl/mae_finetune_careful*.yaml`) is likewise a labelled variant.
- `asymmetric.crops_per_frame` (default 1) and the frame cache change the cost of an epoch, not the evaluation protocol.
- Track 2 pretraining must exclude the fold's test detector (`train_ssl_pretrain --fold N`); a pretrain checkpoint is only valid for its own fold.

---

## Pass Criteria

A model is **detector-agnostic** only if on **every** fold:

1. **Relative degradation <= X%** — fold AP within X% of the within-detector oracle
2. **Absolute AP >= Y** — fold AP clears a minimum operational threshold

X and Y were to be set after Phase 4 results. They are stored in `configs/base.yaml` as
`benchmark.detector_agnostic_max_relative_degradation` and
`benchmark.detector_agnostic_min_absolute_ap` and are **still `null`** (as of
2026-10-22), so the pass/fail test is not yet applied; they also depend on the
within-detector oracle, which has not been run.

Partial pass (3/4 folds) is reported but does not count as passing.

---

## Reproducibility Checklist

- [x] `configs/base.yaml` `benchmark.split_seed` recorded (the split itself is deterministic, see above)
- [x] Split artifacts written per fold to `checkpoints/asymmetric_splits/fold_<N>.json` (not committed)
- [ ] W&B runs tagged `strict_lodo` / `semi_supervised_lodo` — not done: the submit scripts tag runs by track (e.g. `supervised,resnet18,asymmetric-pipeline,lodo-cached`, `ssl-pretrain`, `ssl-finetune`)
- [ ] Oracle runs logged alongside LODO runs
- [ ] Precision-recall curves exported for all folds
- [x] Run name prefix recorded and generation kept separate (`--run-name-prefix`)
- [x] `results.json` (with `training` block) kept per fold; re-evaluations go to `results.inference.json`
