# Testing Guide

1360 tests across 44 test files (counted with `pytest tests/ --collect-only -q` on 2026-12-23; a full run on that date gave 1352 passed and 8 skipped). Test counts per file are in the map below.

## Running Tests

```bash
# Full suite (what CI runs)
pytest tests/ -v

# Single file
pytest tests/test_evaluation.py -v

# Single test
pytest tests/test_evaluation.py::test_average_precision_perfect -v

# Single class
pytest tests/test_normalize.py::TestNormalizationOrder -v
```

There is no pytest configuration file and **no custom markers** — the only markers in use are `parametrize` and `skipif`. Do not rely on `-m "not slow"`; no test carries that marker. Tests that need real data or an existing cache skip themselves (for example `tests/test_frame_cache.py::TestBitExactnessAgainstRealData`, which needs the real frame cache on disk).

### CI

`.github/workflows/ci.yml` runs on pushes to `main` and `phase-NN` branches and on pull requests to `main` and `phase-**`, on Python 3.11 with `ubuntu-latest`:

1. `apt-get install libgl1 libglib2.0-0` (system libraries for the Qt/plotting dependencies); a `concurrency` group cancels a superseded run on the same ref
2. `pip install -r requirements-ci.txt` — CPU-only torch/torchvision, h5py, numpy, pyyaml, timm, wandb, fabio, black, pytest, ruff, mypy, PyQt5, pyqtgraph, scipy, matplotlib, scikit-image, pyFAI, and Reborn from the `gihan` branch of the Kirian Lab GitLab repo
3. `black --check src/ tests/`
4. `ruff check . --output-format=github` and `mypy`, both report-only (`continue-on-error: true`, config in `pyproject.toml`): findings never fail the job
5. `pytest tests/ -v`

So **run `black src/ tests/` before pushing** or CI fails before the tests start. A separate workflow, `.github/workflows/dashboard.yml`, runs only for changes under `dashboard/**` (or to the workflow file itself) on pushes to `main` and `phase-NN` and on pull requests to `main` and `phase-**`: Node 24, then `npm ci`, `npm run typecheck`, `npm test` and `npm run build` in `dashboard/`. The dashboard has its own suites (vitest via `npm test`, Playwright end-to-end tests run locally with `npm run e2e`); the Python suite does not depend on it.

Local setup without the full environment:

```bash
pip install -r requirements-ci.txt
pytest tests/ -v
```

---

## Test File Map

| Test file | Tests | What it covers | Key fixture / helper |
|-----------|-------|---------------|----------------------|
| `test_augmentation.py` | 20 | `augment.py`: rot90, flip, cutout, pad_border, patch_grid | `np.random.default_rng()` |
| `test_normalize.py` | 25 | `normalize.py`: GCN zero-mean, LCN local stats, masked LCN, `lcn_torch` parity | synthetic arrays |
| `test_io.py` | 29 | `io.py`: read_frame, read_embedded_labels, count_frames | tmp HDF5 files |
| `test_geometry_assembly.py` | 10 | `geometry.py`: panel assembly, detector description reading | mock geometry objects |
| `test_pipeline.py` | 12 | `pipeline.py`: assemble_only, fill_gaps_after_gcn, preprocess_eval_patches | synthetic frames |
| `test_preprocessing.py` | 48 | Integration: full preprocessing from raw frame to patch | synthetic CXI |
| `test_hitfinders.py` | 23 | All hitfinder backends + `get_hitfinder()` factory + MockHitfinder | `MockHitfinder` |
| `test_dataset.py` | 14 | `UnlabeledDataset`, `MultiFrameCXIDataset` (deprecated), loaders | synthetic CXI + `MockHitfinder` |
| `test_asymmetric_dataset.py` | 45 | `AsymmetricCXIDataset`: centroid crops, miss crops, peak-aware cutout, `crops_per_frame`, epoch-varying crops, positive jitter | `MockHitfinder` |
| `test_frame_cache.py` | 51 | `_compute_gcn_frame` / `_load_gcn_frame` split, manifest staleness, two-tier resolution, damaged-entry fallback, cache-from-config, local-copy checks and warnings, LODO wiring, bit-exactness gate (skipped without a real cache) | synthetic CXI fixture |
| `test_sync_frame_cache.py` | 49 | `scripts/sync_frame_cache.py`: what is copied, when the copy is refused, permissions and swapped directories, concurrent runs | tmp source and destination folders |
| `test_models.py` | 4 | `build_supervised_model()` for resnet18/50 | `torch.zeros()` |
| `test_train_supervised.py` | 3 | `train_one_epoch()`: loss decreases, returns metrics dict | small synthetic loader |
| `test_train_asymmetric_resume.py` | 12 | Resume-from-checkpoint logic in `src/training/train_asymmetric.py` | tmp checkpoint dir |
| `test_run_naming.py` | 85 | Run-name prefix patterns, fold run names, checkpoint collision / resume / override gate | tmp checkpoint dir |
| `test_override_marker.py` | 11 | `override_applied.json`: a requeued SLURM job resumes instead of overriding again | `SLURM_JOB_ID` / `SLURM_RESTART_COUNT` env |
| `test_wandb_identity.py` | 35 | W&B run id file, rotation (`-o2`, `-o3`), `overridden` tagging | faked `wandb` |
| `test_wandb_isolation.py` | 3 | No test may reach W&B by accident (`wandb_enabled()` creates a process-wide singleton) | — |
| `test_training_block.py` | 47 | `results.json` `training` block (`configured_epochs`, `last_epoch`, `best_epoch`, `early_stopped`) driven by scripted validation F1 scores; `last.pt` resume (continues after the last epoch, keeps best F1 and the patience count, loads its weights and optimizer state, legacy `best.pt`-only dirs, a larger patience continues a stopped run, a newer `best.pt` is resumed from with its weights and optimizer state and its epoch logged to W&B, the NaN fallback `best.pt` is not, a `last.pt` missing a key is refused even with a newer `best.pt`, an older `best.pt` is only memory-mapped, checkpoints load on the CPU for evaluation too), `epoch<N>.pt` saved before `best.pt` and `last.pt`, checkpoint written before the W&B log, a resume logs its first epoch, `restored_epoch` passed to `wandb_id_for_training`, override deletes `last.pt`, `*.tmp` and the score files; the test blocks carry recall at fixed FPR, `scores.npz` is written, and recall is logged for the test only, not per validation epoch | tiny fake fold |
| `test_inference_only.py` | 73 | `--inference-only`: result helpers, the `_train_fold` inference path (`scores.npz` with `results.json`, `scores.inference.npz` with the side file, scores written before results, the aggregation stored, vote or max), CLI wiring | faked `wandb`; the training loader raises if built |
| `test_orchestrator_inference.py` | 30 | Orchestrator scripts' `inference` answer, run against a stub `sbatch` | temp dir with fake `sbatch` on `PATH` |
| `test_ssl_dataset.py` | 13 | `SSLPretrainCXIDataset` — random valid-region crops for MAE pretraining | synthetic CXI + valid-pixel mask |
| `test_ssl_model.py` | 52 | `src/models/ssl.py` — MAE ViT-S/16 builder, masking, pixel MSE loss | `torch.zeros()` |
| `test_train_ssl.py` | 45 | SSL pretraining and fine-tuning loops (CPU smoke test, `MockHitfinder`; resume loads `last.pt` on the CPU) | small synthetic loader |
| `test_ssl_main_requeue.py` | 6 | A requeued SSL launch through the real `main()` entry points | tmp run dir |
| `test_submit_script_parity.py` | 10 | The bash copies of the run-name prefix regexes and the seed lookup in the SSL submit scripts match `run_naming.py` and `load_config()`; the seed block is identical across the orchestrators and logs are created after the seed check | — |
| `test_deprecated_scripts.py` | 23 | The seven legacy v1 submit scripts refuse to run and name their replacement | temp dir with stub `sbatch` / `python` |
| `test_evaluation.py` | 62 | `metrics.py`: AP, AUC-ROC, F1 edge cases, `recall_at_fpr` (hand-worked: tie groups, coarse vote scores, one class only) and `recall_at_fprs` (equal to the original per-target scan); NaN or infinite scores raise in all four metric functions, empty input keeps its result; `benchmark.py` helpers, `run_on_loader` with NaN scores (NaN keys and a warning), the breakdown's `ap_max` / `auc_max` NaN with a warning on a non-finite max-tile score, its vote entries NaN on a non-finite vote score | `np.array` fixtures |
| `test_aggregate_lodo_results.py` | 17 | `scripts/aggregate_lodo_results.py` — grouping by (prefix, suffix, seed), the legacy `seed*` key, `--pool-seeds` pooling and menu listing, `--metric` with the `results.inference.json` fallback (marked `*`, also under `--pool-seeds`), `n/a`, unknown keys rejected, a pooled fold averaging the seeds that have the key (`+`, in the default table too, unmarked when every seed has every key), fold counts in the summary | temp checkpoint dirs |
| `test_recall_fpr_stability.py` | 46 | `scripts/recall_fpr_stability.py` — the bootstrap spread shrinks with more negatives, sizes above the negative count, reproducible with a seed, the decision rule, score files read and JSON written, runs without scores listed, one-class runs reported, no measured run or too few negatives fails a target (a run with no negatives is undefined, not underpowered), positive `--sizes` / `--n-boot`, session resampling wider than frame resampling, the session width scaled by √(S/(S−1))·t(S−1)/z and the wider unit deciding, the widest run deciding (either order), fewer than 5 sessions with positives or with negatives (S = 10 with 4 or 3 of them counts as 4 or 3; frame-only resampling exempt) and a one-class resample chance above 1% failing a target (the exact per-session chance, checked by hand and against resampling, and the resample count as backup), the session scale taken from the sessions with positives or with negatives, whichever are fewer, the covered-run count, an empty split listed instead of crashing, the no-usable-file exit naming the runs, `--split` / `--score` picking their arrays and `--score` defaulting to the stored aggregation (vote for a file without one), smaller sizes drawn from the original negatives, both targets from the same resamples, a score file newer than its results file is incomplete (equal times are complete; no usable pair is incomplete, not missing), `--unit both` needs session ids, a matching `evaluation_id` pairing files whatever their times and a different one making the score file incomplete, an unreadable score file incomplete rather than fatal, a run with NaN scores listed under `nonfinite`, strict JSON with its folder created | synthetic Gaussian scores |
| `test_patch_eval.py` | 22 | Patch-level centroid crop geometry, patch-grid evaluation | synthetic canvas + centroids |
| `test_vote_aggregation.py` | 17 | Vote aggregation: frame score formula, threshold behavior; `run_patch_agg` recall keys and scores (only with `return_test_metrics`, NaN with no frames, aggregation and max-tile scores kept apart, the headline following `aggregation`) the scores' session ids aligned across sessions, a NaN max-tile score giving NaN `max_*` keys and a warning while the headline keys stay, a NaN frame score under `max` giving NaN `ap`, `auc_roc`, `f1`, `threshold` with the scores kept, a NaN patch under `vote` leaving the headline, warning with the patch count, and NaN-ing `ap_max` / `auc_max` and the `max_*` recall keys, a fully diverged model giving NaN headline keys, finite scores emitting no such warning | synthetic patch scores |
| `test_config.py` | 11 | `load_config()`: base merge, model values win, missing file; the seed helpers (`seed_arg`, `apply_seed_override`) | tmp YAML files |
| `test_seed_override_wiring.py` | 30 | `--seed` end to end: `seed_arg` bounds, `apply_seed_override`, the legacy seed-42 sampling stream vs `SeedSequence` for other seeds (no cross-seed aliasing), the required loader `seed` (`TypeError`), orchestrators refusing a leaked `TRAIN_SEED`, usage-error exit 2, atomic `save_split_artifact` | stub `sbatch` / `module` / `python` / `sinfo` / `squeue` on `PATH` |
| `test_collect_since.py` | 18 | `.claude/skills/progress-report/scripts/collect_since.py`: the read-only helpers of the digest script (date-window selection of progress-note sections and the PR/commit digest) | inline sample notes |
| `test_measure_crop_stats.py` | 8 | `scripts/measure_crop_stats.py`: jitter-mode statistics (valid and pad fractions, peaks per crop), the `centred+within_frame` mode and its wiring (no jitter, in-frame bounds), and `inframe_centring_shift()` / `summarise_shift()` (the share of positives the in-frame clip moves off-centre, checked against `_path_a_crop`) | — |
| `test_measure_padding_effect.py` | 4 | `scripts/measure_padding_effect.py` gap-heavy tile exclusion | — |
| `test_guard_hook.py` | 252 | `.claude/hooks/guard_destructive.py`: the PreToolUse Bash guard, with deny / ask / allow tables (secrets reads and key printing, force-push, `git add -f` of local-only files, recursive `rm`, destructive git, branch switch in the main checkout, `scancel`, the `gh pr create` gate on a `ready` report) and the CLI's JSON output, including failing to `ask` when the hook itself errors | `StubCtx`, `action()`, `_run_hook()` |
| `test_checkpoint_io.py` | 3 | `src/training/checkpoint_io.py`: atomic write leaves no tmp; a write that dies mid-save keeps the previous file; save, fsync, then rename, in that order | — |
| `test_diagnose_crop_shortcut.py` | 5 | `pair_metrics` of `scripts/diagnose_crop_shortcut.py`: AP and AUC of separable scores, an empty group gives None, a NaN or infinite score gives None and a warning on stderr | `np.array` fixtures |
| `test_submit_inference_grid.py` | 20 | `scripts/submit_inference_grid.sh` in a temporary repo with fake checkpoints and a fake `sbatch` and `squeue`: `--help` and unknown modes, the pilot dry run (the two commands as run, under `env -i`, nothing submitted), `--submit` calling `sbatch` without the caller's `CONDA_PREFIX` / `PYTHONPATH` and writing the manifest, `USER` unset, refusal while an earlier batch is queued or when `squeue` fails or is missing, skipping a finished result but re-scoring an empty, stale or scores-less one, `--submit` sending nothing when a run is missing, a failing `sbatch` and an empty job id, a missing `best.pt`, all 8 arms (config, run suffix, `--linear-probe`, 12 jobs each) against independently written run names, the ResNet18 jitter suffix coming from its config | fake `sbatch`, `squeue`, `tmp_path` |
| `test_backup_docs.py` | 19 | `.claude/hooks/backup-docs.sh`: copies the local-only docs into a git repo outside the checkout | temp dirs, real `git` |
| `test_on_git_commit_hook.py` | 36 | `.claude/hooks/on-git-commit.sh` fires on the payload Claude Code really sends for Bash (`tool_response` carries `stdout`, not `output`) | JSON payloads built from the documented shape |
| `test_settings_hooks.py` | 53 | The project hooks in `.claude/settings.json` (the graphify hint stays quiet) | `.claude/settings.json` |
| `test_stage2_crop_configs.py` | 14 | Stage 2 crop-arm configs (`-inframe`, `-jitteronly`) differ from their full-jitter parent only in `positive_jitter`, `crop_within_frame` and the run suffix; `check_crop_options` accepts them | `configs/**/*.yaml` |

Some files test behaviour that spans modules or scripts rather than mirroring one `src/` module (the run-lifecycle, orchestrator and submit-script tests).

---

## Key Fixtures

**`conftest.py` (repo root)** only inserts the project root into `sys.path` so tests can `from src... import`.

**`tests/conftest.py`** defines shared fixtures, two of them `autouse`:

- `wandb_disabled` (autouse) — sets `WANDB_MODE=disabled` for every test and calls `wandb.teardown()` afterwards, so W&B's process-wide singleton cannot freeze settings for later tests (CI has no API key); a test that needs another mode sets or deletes `WANDB_MODE` itself
- `fake_jungfrau_assembly_via_dataset` (autouse) — monkeypatches `src.data.dataset.assemble_only` so that Jungfrau frames whose shape is not (2164, 2068) go through a `_to_2d()` passthrough (many tests use undersized synthetic Jungfrau frames that real assembly would reject); every other frame still goes to the real `assemble_only`
- `fake_jungfrau_assembly_via_pipeline` (opt-in) — the same patch applied to `src.preprocessing.pipeline.assemble_only`

Other than these, each test file builds its own synthetic data.

**`MockHitfinder`** (`src/hitfinders/base.py`, exported from `src.hitfinders`) — returns a fixed set of centroids. Use it any time a test needs a hitfinder without running PF8:

```python
from src.hitfinders import MockHitfinder
hf = MockHitfinder(peaks=np.array([[100, 100], [200, 200]], dtype=np.float32))
centroids = hf.find_peaks(frame)   # always returns the fixed peaks (copy)
```

---

## Adding a New Test

1. **Pick the right file.** Most test files mirror one `src/` module. If your code is in `src/preprocessing/normalize.py`, the test goes in `tests/test_normalize.py`. For run lifecycle (naming, override, W&B ids, inference-only) or shell scripts, use the matching file in the map above.

2. **Use synthetic data, not real CXI files.** Create minimal arrays:

   ```python
   def test_my_function():
       frame = np.zeros((512, 512), dtype=np.float32)
       frame[100, 100] = 1000.0    # one bright pixel
       result = my_function(frame)
       assert result.shape == (512, 512)
   ```

3. **Test the failure case first.** Write a test that asserts the behavior you want *before* implementing it.

4. **Use `MockHitfinder` instead of PF8** to avoid needing `_pf8_wrap.so` in CI:

   ```python
   hf = MockHitfinder(peaks=np.array([[112, 112]], dtype=np.float32))
   dataset = AsymmetricCXIDataset(session_ids, session_map, hitfinder=hf, ...)
   ```

5. **Never touch W&B, SLURM, or a real cache from a test.** W&B is disabled by the autouse fixture (fake it if you need to inspect calls); shell scripts are run in a temp directory with stub `sbatch` / `python` first on `PATH`; anything needing a real cache must `pytest.skip` when the cache is absent, as `TestBitExactnessAgainstRealData` does.

6. **There is no `slow` marker.** If a test is expensive, make it skip itself when its prerequisites (real data, GPU) are missing rather than inventing a marker.

7. **Run `black src/ tests/` before committing** — CI runs `black --check` first.
