# Geomodel bat-fix: plan and progress

Living document. Updated as work progresses.

## Problem
The released geomodel (v3.0.2) predicts birds well but scores bats (Chiroptera)
at the noise floor everywhere, so it cannot serve as a range filter for acoustic
bat classifiers. See upstream issue #17.

Root causes: (1) taxonomy gaps (two common European bats missing), (2)
`min_obs_per_species` dropping under-recorded bats, (3) a presence-only loss
dominated by ~11k birds that swamps the ~280 bats.

## Status: bat fix WORKING (2026-06-22)
Retrained on fresh global GBIF with the taxonomy additions and pipeline fixes.
Bats now score meaningfully and geographically coherently; birds unaffected.

Baseline scorecard from `eval_bats.py` (12 European cities x summer weeks 24/28/32
vs out-of-range contrast points):

| Bat | presence prob | pass (>=0.05) |
|---|---|---|
| Pipistrellus pygmaeus | 0.332 | yes |
| Myotis daubentonii | 0.313 | yes |
| Nyctalus noctula | 0.268 | yes |
| Plecotus auritus | 0.257 | yes |
| Pipistrellus nathusii | 0.147 | yes |
| Vespertilio murinus | 0.095 | yes |
| Eptesicus nilssonii | 0.086 | yes |
| Eptesicus serotinus | 0.042 | no (southern species, northern-weighted panel) |

7/8 pass; out-of-range contrast ~0 (mean separation ratio is enormous, so the
model learned real range structure rather than predicting bats everywhere).
Single-point check at Helsinki (60.17, 24.94) week 28: bats 0.023-0.155 vs the
v3.0.2 floor of 0.002-0.016 (6x-59x). Birds unaffected (top species 0.88-0.93).

## Done
- Merged 5 bugfix branches (#12-#16): h3_index normalize (critical: prevents a
  silent empty join), haversine nearest-neighbour env fill, narrowed
  checkpoint-load except, export validation return contract, and two European
  bats added to taxonomy (E. nilssonii, E. serotinus).
- Two training bugs fixed: restore best checkpoint into the model before
  export/eval; stabilise the GeoScore denominator so best-model selection is
  comparable across epochs. Unit test added (`tests/test_metrics.py`).
- TF32 / cuDNN benchmark enabled for throughput.
- Trained model_scale 0.75, batch 8192, early-stopped, best GeoScore 0.4965.
- `eval_bats.py`: objective bat scorecard harness for A/B'ing experiments.
- GPU target-build (COO scatter): ~4x faster training loop, targets bit-identical.
- Per-class loss multiplier (`--class_loss_weight`): mammalia=6.0 retrain beats
  the baseline on GeoScore, bat presence, and bird anchor. Shipped as v2.

## Data
Two GBIF SIMPLE_CSV downloads: the non-Aves classes
(Mammalia/Amphibia/Reptilia/Insecta) all years, plus Aves bounded to 2024-2025
for size. Joined with the existing 50 km environmental grid into a combined
parquet of 287,525 H3 cells x 48 weeks. All 8 target bats survive `min_obs` with
thousands of georeferenced records each.

## Next steps
### Tier 0 - make improvement measurable
- [x] Bat-eval harness (`eval_bats.py`)
- [ ] Spatial-block validation split (current random split leaks via spatial autocorrelation, inflating GeoScore)

### Tier 1 - quality / push the laggard
- [x] Per-class loss multiplier at the LOSS level (`--class_loss_weight`, e.g.
  "mammalia=6.0"; never the target-value channel). Retrained with
  `mammalia=6.0` (879 mammal species boosted). Net improvement on every
  headline metric vs the un-weighted baseline: GeoScore 0.4965 -> 0.5080, bat
  presence_mean 0.193 -> 0.213, bird anchor 0.773 -> 0.817 (no regression),
  geographic contrast still ~0 (no decalibration). Per-bat deltas mostly
  positive (V. murinus +0.061, Nyctalus +0.048); one mild regressor
  (Plecotus -0.021, still 0.236). Recommended training flag going forward.
- [ ] Class-aware `min_obs` (lower threshold for mammals)
- [ ] E. serotinus stays ~0.043 even at 6x loss weight -> its weakness is
  data/range coverage (southern species, sparse + northern-panel bias), NOT
  loss weighting. Fix via data (broaden range eval / more southern records),
  not a bigger multiplier.

### Tier 2 - throughput
- [x] Build the dense target matrix on the GPU via sparse COO scatter. Profiling
  showed the CPU collate (25%) plus the 342 MB dense-target H2D transfer (30%)
  dominated each iteration. The collate now emits compact COO coordinates
  (vectorized, no per-sample loop) and the dense target is rebuilt on the GPU in
  `train_epoch`/`validate`. Target is bit-identical to the old path (verified);
  `--cpu_collate` restores the legacy path. Result: train throughput ~10 -> ~40
  it/s (about 4x). Loss code unchanged.
- [x] Faster validation. Profiling found the watchlist block copied the full
  `(B, 10422)` probs+labels to host every batch (~340 MB x 172) just to read
  ~18 watchlist columns. Now `index_select` those columns on GPU and transfer
  the tiny slice. Metrics bit-identical (max abs diff 0.0 across all 44).
  Validation 36.4s -> 12.4s (2.9x); per-epoch ~76s -> ~52s on top of Tier 2.
- [ ] (optional) GPU-resident accumulation for the remaining ~8s of per-batch
  `.item()` syncs + full-vocab argsort in validate() — broader refactor, own PR.
- [ ] (optional) `--val_every N` opt-in — changes early-stop granularity, own PR.

### Tier 3 - integrate and ship
- [ ] Rebase onto current upstream main (post #18) for the soft-target / autotune infrastructure. Keep ubiquitous-species injection and frequency weighting OFF for controlled bat comparisons.
- [ ] ONNX export of the retrained model
- [ ] Reproducible training recipe; offer an upstream PR

## Decisions and gotchas
- Frequency weighting writes weights into the target value; inverting it to boost
  rare species (bats) BACKFIRED badly (bats collapsed to ~0). Any class weighting
  must stay at the loss level.
- Upstream PR #18 (soft targets, ubiquitous-species injection, autotune) does not
  address the bat-floor root cause. Rebase later for the infrastructure; disable
  its ubiquitous injection for clean bat comparisons.
- Evaluate every experiment with `eval_bats.py` for a single comparable number,
  not by eyeballing individual points.

## Session state — 2026-06-22 (resume here)

Branch `retrain/bat-fix` (pushed to fork) holds the whole effort: 5 merged
bugfix branches, the two GeoScore/checkpoint training bug fixes, the GPU
target-build + faster-validation perf work, the `--class_loss_weight` lever,
`eval_bats.py`, and this plan.

GitHub artifacts:
- Upstream issue #17 (bat absence): open, bat-fix results posted.
- Upstream PR #19 (training throughput: GPU target-build + watchlist gather):
  open, awaiting maintainer/Gemini review.

Models (durable, off the gitignored working tree):
- v1 (no class weighting), best GeoScore 0.4965.
- v2 (`--class_loss_weight mammalia=6.0`), best GeoScore 0.5080 — shipped; better
  bats (presence_mean 0.213 vs 0.193) and birds (anchor 0.817 vs 0.773).
Raw GBIF, combined.parquet, and both models are archived together with a manifest
containing the GBIF download keys (re-fetchable ~6 months).

Recommended training command (current best):
`python train.py --data_path <combined.parquet> --model_scale 0.75 --num_epochs 100 \
  --batch_size 8192 --num_workers 16 --lr 0.001 --device cuda --class_loss_weight "mammalia=6.0"`

### Next session — start here
1. Check PR #19 review (Gemini auto-reviews; only post `/gemini review` after a fix push). Address feedback.
2. Tier 0: implement spatial-block validation split, retrain, compare with `eval_bats.py` vs v2.
3. E. serotinus is data/range-limited (not loss): broaden its eval coverage / records rather than raising the multiplier.
4. Optional: rebase `retrain/bat-fix` onto post-#18 upstream main for soft-target/autotune infra (ubiquitous injection OFF for clean bat A/B); ONNX-export v2; consider a bat-fix recipe PR.
