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
- [ ] Per-class loss multiplier at the LOSS level (e.g. `--class_loss_weight mammalia=8`). Never via the target-value channel (that approach backfired and collapsed bats).
- [ ] Class-aware `min_obs` (lower threshold for mammals)
- [ ] Investigate E. serotinus / E. nilssonii range coverage vs expectation

### Tier 2 - throughput
- [x] Build the dense target matrix on the GPU via sparse COO scatter. Profiling
  showed the CPU collate (25%) plus the 342 MB dense-target H2D transfer (30%)
  dominated each iteration. The collate now emits compact COO coordinates
  (vectorized, no per-sample loop) and the dense target is rebuilt on the GPU in
  `train_epoch`/`validate`. Target is bit-identical to the old path (verified);
  `--cpu_collate` restores the legacy path. Result: train throughput ~10 -> ~40
  it/s (about 4x). Loss code unchanged.
- [ ] Faster / less frequent validation (mAP over the full vocab is the per-epoch cost)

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
