"""Bat-fix evaluation harness for the BirdNET geomodel.

Produces a single, comparable scorecard for any checkpoint so bat-fix
experiments can be A/B'd objectively instead of eyeballing a few points.

It scores a fixed panel of resident European bats at PRESENCE sites
(European cities, summer weeks where these bats occur) versus CONTRAST sites
(clearly out-of-range tropics / ocean / desert), and a bird-regression anchor
(common European birds at the same presence sites, which must stay high).

Headline metrics:
  - n_bats_pass: bats whose mean presence probability >= --pass_threshold
  - bat_presence_mean / bat_contrast_mean: should be high / near zero
  - bat_separation_ratio: presence/contrast (geographic signal, not flat-everywhere)
  - bird_anchor_mean: regression guard, should stay ~0.85-0.93

Usage:
    python eval_bats.py --checkpoint checkpoints/checkpoint_best.pt
    python eval_bats.py --checkpoint <ckpt> --json scorecard.json
"""

import argparse
import json

import numpy as np
import torch

from predict import _load_model_and_labels

# Resident European bat panel (scientific name, common name).
BAT_PANEL = [
    ("Myotis daubentonii", "Daubenton's bat"),
    ("Pipistrellus pygmaeus", "Soprano Pipistrelle"),
    ("Pipistrellus nathusii", "Nathusius' Pipistrelle"),
    ("Nyctalus noctula", "Common Noctule"),
    ("Plecotus auritus", "Brown long-eared bat"),
    ("Eptesicus nilssonii", "Northern Bat"),
    ("Vespertilio murinus", "Particoloured Bat"),
    ("Eptesicus serotinus", "Serotine Bat"),
]

# Common, widespread European birds — regression anchor (must stay high).
BIRD_ANCHOR = [
    "Parus major", "Anas platyrhynchos", "Larus canus",
    "Motacilla alba", "Hirundo rustica", "Turdus merula",
]

# Presence: European cities within the panel's summer range (lat, lon).
PRESENCE_CITIES = [
    (60.17, 24.94),  # Helsinki
    (59.33, 18.07),  # Stockholm
    (55.68, 12.57),  # Copenhagen
    (52.52, 13.40),  # Berlin
    (48.86, 2.35),   # Paris
    (51.51, -0.13),  # London
    (50.08, 14.44),  # Prague
    (52.23, 21.01),  # Warsaw
    (59.91, 10.75),  # Oslo
    (47.50, 19.04),  # Budapest
    (53.35, -6.26),  # Dublin
    (46.05, 14.51),  # Ljubljana
]
PRESENCE_WEEKS = (24, 28, 32)  # summer (peak bat activity)

# Contrast: clearly out-of-range for European bats.
CONTRAST_POINTS = [
    (-3.0, -60.0),   # Amazonia
    (-25.0, 133.0),  # Australia interior
    (0.0, -150.0),   # mid-Pacific
    (23.0, 13.0),    # Sahara
    (-33.9, 18.4),   # Cape Town
    (1.35, 103.8),   # Singapore
]


def score_points(model, dev, points, weeks, n_species, batch=4096):
    """Mean per-species probability over points x weeks. points: (P,2) lat,lon."""
    pts = np.asarray(points, dtype=float)
    lat = np.repeat(pts[:, 0], len(weeks))
    lon = np.repeat(pts[:, 1], len(weeks))
    wk = np.tile(np.array(weeks, dtype=np.float32), len(pts))
    accum = np.zeros(n_species, dtype=np.float64)
    total = len(lat)
    for s in range(0, total, batch):
        e = min(s + batch, total)
        lt = torch.tensor(lat[s:e], dtype=torch.float32, device=dev)
        ln = torch.tensor(lon[s:e], dtype=torch.float32, device=dev)
        wt = torch.tensor(wk[s:e], dtype=torch.float32, device=dev)
        with torch.no_grad():
            out = model(lt, ln, wt, return_env=False)
            p = torch.sigmoid(out['species_logits']).cpu().numpy()
        accum += p.sum(axis=0)
    return accum / total


def main():
    ap = argparse.ArgumentParser(description="Bat-fix evaluation scorecard")
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--json', default=None, help='Optional path to write JSON scorecard')
    ap.add_argument('--pass_threshold', type=float, default=0.05)
    a = ap.parse_args()

    model, labels, dev = _load_model_and_labels(a.checkpoint, a.device)
    n_species = len(labels)
    sci_to_idx = {sci.lower(): idx for idx, (_code, sci, _com) in labels.items()}

    pres = score_points(model, dev, PRESENCE_CITIES, PRESENCE_WEEKS, n_species)
    con = score_points(model, dev, CONTRAST_POINTS, PRESENCE_WEEKS, n_species)

    rows, missing = [], []
    for sci, com in BAT_PANEL:
        idx = sci_to_idx.get(sci.lower())
        if idx is None:
            missing.append(sci)
            continue
        p, c = float(pres[idx]), float(con[idx])
        rows.append({'sci': sci, 'common': com, 'presence': p, 'contrast': c,
                     'ratio': p / max(c, 1e-6),
                     'pass': p >= a.pass_threshold})

    bird_scores = [float(pres[sci_to_idx[s.lower()]]) for s in BIRD_ANCHOR
                   if s.lower() in sci_to_idx]

    n_pass = sum(1 for r in rows if r['pass'])
    headline = {
        'checkpoint': a.checkpoint,
        'n_bats_evaluated': len(rows),
        'n_bats_pass': n_pass,
        'pass_threshold': a.pass_threshold,
        'bat_presence_mean': float(np.mean([r['presence'] for r in rows])) if rows else 0.0,
        'bat_contrast_mean': float(np.mean([r['contrast'] for r in rows])) if rows else 0.0,
        'bat_separation_ratio': float(np.mean([r['ratio'] for r in rows])) if rows else 0.0,
        'bird_anchor_mean': float(np.mean(bird_scores)) if bird_scores else None,
        'missing_from_vocab': missing,
    }

    print(f"\n=== Bat-eval scorecard: {a.checkpoint} ===")
    print(f"Presence: {len(PRESENCE_CITIES)} EU cities x weeks {PRESENCE_WEEKS} | "
          f"Contrast: {len(CONTRAST_POINTS)} out-of-range pts\n")
    print(f"{'Bat':<26}{'presence':>10}{'contrast':>10}{'ratio':>9}  pass")
    print("-" * 63)
    for r in sorted(rows, key=lambda x: -x['presence']):
        print(f"{r['sci']:<26}{r['presence']:>10.4f}{r['contrast']:>10.5f}"
              f"{r['ratio']:>9.1f}  {'Y' if r['pass'] else '.'}")
    ba = headline['bird_anchor_mean']
    print(f"\nHEADLINE  bats_pass={n_pass}/{len(rows)}  "
          f"presence_mean={headline['bat_presence_mean']:.4f}  "
          f"contrast_mean={headline['bat_contrast_mean']:.5f}  "
          f"sep_ratio={headline['bat_separation_ratio']:.1f}  "
          f"bird_anchor={ba:.3f}" if ba is not None else "")
    if missing:
        print(f"MISSING from vocab: {missing}")

    if a.json:
        with open(a.json, 'w') as f:
            json.dump({'headline': headline, 'bats': rows,
                       'bird_anchor_scores': bird_scores}, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == '__main__':
    main()
