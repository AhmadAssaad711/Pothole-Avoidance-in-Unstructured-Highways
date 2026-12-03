"""Highway + pothole reward table: held-out test pool, 28 pothole-aware MTM vehicles, followers guard,
no filter.  One row per reward step, validation-selected checkpoints, mean and 95% t-interval over
fine-tuning seeds.  "Empty road" is the same pool with the traffic removed (the *_v1 test dirs).

Avoid rate counts an avoidable pothole as hit only beyond 10% penetration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[2]
P = WS / "artifacts" / "potholes"
G = P / "gres_v1"


def runs(stem: str, picks: list[str]) -> list[tuple[Path, Path]]:
    return [(G / f"test_{stem}_{p}", G / f"test_{stem}_{p}_v1") for p in picks]


ARMS = [  # (label, [(traffic dir, empty-road dir)], seed filter for shared dirs)
    ("S_pen1 s0, no traffic training", [(P / "traffic_v3" / "test_Spen1s0_v28_aware_fguard", P / "sev_v1" / "test_S_pen1")]),
    ("+ traffic terms, CBF penalty (rear ignored)", [(G / "test_R_conf_600k", G / "test_R_conf_600k_v1")]),
    ("+ rear-aware penalty (followers brake 3 m/s²)",
     [(G / "test_R_conf_ab_600k", G / "test_R_conf_ab_600k_v1")] + runs("R_conf_ab", ["s1_525k", "s2_525k"])),
    ("  (gate deadband + skip prior; architecture)", runs("R_conf_ab_dbs", ["s0_525k", "s1_450k"])),
    ("+ whole-charge cap (c = 0.2)", runs("R_conf_ab_dbs_c02", ["s0_225k", "s1_300k"])),
    ("+ acceleration-only cap (c = 0.05)", runs("R_conf_ab_dbs_ac005", ["s0_150k", "s1_600k", "s2_375k"])),
    ("+ damage weight ×2, μ ÷2", runs("R_conf_ab_dbs_ac005_x2", ["s0_450k", "s1_525k"])),
    ("+ damage weight ×4, μ ÷4", runs("R_conf_ab_dbs_ac005_x4", ["s0_375k", "s1_375k", "s2_300k", "s3_375k"])),
]


def metrics(d: Path, seed: int | None = None) -> dict:
    e = pd.read_csv(d / "episodes.csv")
    en = pd.read_csv(d / "encounters.csv")
    if seed is not None:
        e, en = e[e.training_seed == seed], en[en.training_seed == seed]
    en = en[en.reached.astype(bool)]
    av = en[en.event_kind == "avoidable"]
    hit = av.contact.astype(bool) & (av.max_penetration > 0.10)
    b = en[(en.event_kind == "unavoidable") & en.contact.astype(bool)]
    sp = b.groupby("severity").first_entry_speed_mps.mean()
    km = e.distance_km.sum()
    return dict(crash=(e.collision.astype(bool).sum() if "collision" in e else 0) / km, done=e.completed.mean(), avoid=hit.mean(),
                dmg=e.modeled_damage.sum() / km, lo=sp.get(0.5, np.nan), med=sp.get(1.0, np.nan),
                hi=sp.get(2.0, np.nan))


def ci(v, fmt="{:.2f}") -> str:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return fmt.format(v.mean()) if len(v) else "n/a"
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{fmt.format(v.mean())} ± {fmt.format(h)}"


def main() -> int:
    out = []
    for label, dirs in ARMS:
        t, z = [], []
        for dt, dz in dirs:
            t.append(metrics(dt))
            z.append(metrics(dz, seed=0) if dz.parent.name == "sev_v1" else metrics(dz))
        t, z = pd.DataFrame(t), pd.DataFrame(z)
        out.append({"reward": label, "n": len(t), "crashes/km": ci(t.crash), "done": ci(t.done),
                    "avoid10": ci(t.avoid, "{:.3f}"), "damage/km": ci(t.dmg),
                    "bands lo/med/hi": " / ".join(f"{t[k].mean():.1f}" for k in ("lo", "med", "hi")),
                    "high band": ci(t.hi, "{:.1f}"), "empty dmg/km": ci(z.dmg),
                    "empty bands": " / ".join(f"{z[k].mean():.1f}" for k in ("lo", "med", "hi"))})
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(out).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
