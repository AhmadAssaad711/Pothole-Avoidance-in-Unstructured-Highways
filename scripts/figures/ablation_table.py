"""Reward-ablation table from held-out test evaluations: per-seed metrics, mean and 95% t-interval.

Damage is relative to the straight 16 m/s driver on the same test pool (3.399 per episode).
Avoid rate counts an avoidable pothole as hit only beyond 10% penetration.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
A = WS / "artifacts" / "potholes"
STRAIGHT = 3.399
ARMS = [  # (pair, label, list of episode/encounter dirs or (dir, seed filter))
    ("reference", "Full (S_pen1, 1.05M)", [(A / "sev_v1" / "test_S_pen1", None)]),
    ("mu", "μ = 1.43 (150k)", [(A / "ablation_test" / f"mu143_150k_s{s}", None) for s in (0, 1)]),
    ("mu", "μ = 0 (150k)", [(A / "ablation_test" / f"mu0_150k_s{s}", None) for s in (0, 1)]),
    ("shaping", "with shaping (1.125M)", [(A / "ablation_test" / f"shape_s{s}", None) for s in (0, 1)]),
    ("shaping", "without shaping (1.1M)", [(A / "ablation_test" / f"noshape_s{s}", None) for s in (0, 1, 2)]),
    ("wy", "w_y = 0.417 (750k)", [(A / "ablation_test" / f"wy417_s{s}", None) for s in (0, 1)]),
    ("wy", "w_y = 0 (750k)", [(A / "ablation_test" / f"wy0_s{s}", None) for s in (0, 1)]),
]


def seed_metrics(d: Path) -> pd.DataFrame:
    e = pd.read_csv(d / "episodes.csv")
    en = pd.read_csv(d / "encounters.csv")
    rows = []
    for seed, es in e.groupby("training_seed"):
        ens = en[(en.training_seed == seed) & en.reached.astype(bool)]
        av = ens[ens.event_kind == "avoidable"]
        hit = av.contact.astype(bool) & (av.max_penetration > 0.10)
        b = ens[(ens.event_kind == "unavoidable") & ens.contact.astype(bool)]
        sp = b.groupby("severity").first_entry_speed_mps.mean()
        rows.append(dict(seed=seed, avoid=hit.mean(), damage=es.modeled_damage.mean() / STRAIGHT,
                         lo=sp.get(0.5, np.nan), med=sp.get(1.0, np.nan), hi=sp.get(2.0, np.nan),
                         speed=es.mean_speed_mps.mean(), done=es.completed.mean()))
    return pd.DataFrame(rows)


def ci(v: np.ndarray) -> str:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return f"{v.mean():.3g}" if len(v) else "n/a"
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():.3f} ± {h:.3f}" if abs(v.mean()) < 2 else f"{v.mean():.1f} ± {h:.1f}"


def main() -> int:
    out = []
    for pair, label, dirs in ARMS:
        if not all((d / "episodes.csv").exists() for d, _ in dirs):
            print(f"{label}: missing", file=sys.stderr)
            continue
        m = pd.concat([seed_metrics(d) for d, _ in dirs], ignore_index=True)
        out.append(dict(pair=pair, variant=label, seeds=len(m), avoid=ci(m.avoid), damage=ci(m.damage),
                        low=ci(m.lo), medium=ci(m.med), high=ci(m.hi), speed=ci(m.speed), done=ci(m.done)))
        print(label, m.round(3).to_dict("records"), file=sys.stderr)
    t = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
