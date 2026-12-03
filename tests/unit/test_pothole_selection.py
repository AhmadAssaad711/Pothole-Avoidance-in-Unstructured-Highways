"""Checkpoint selection rule feasible_min_damage."""

from __future__ import annotations

import pandas as pd

from scripts.evaluation.evaluate_pothole_policies import select_checkpoint


def _summary(rows):
    keys = ("checkpoint_steps", "completion_rate", "mean_speed_mps", "forced_entry_speed_low",
            "forced_entry_speed_high", "modeled_damage_mean", "return_budget_mean")
    frame = pd.DataFrame([dict(zip(keys, r)) for r in rows])
    frame["checkpoint"] = [f"model_{s:07d}.zip" for s in frame.checkpoint_steps]
    return frame


def test_feasible_min_damage_ignores_the_untrained_cruiser():
    summary = _summary([
        (0, 1.00, 14.9, 15.0, 15.0, 3.8, 996.0),       # untrained: never slows -> gap 0, best return budget
        (75000, 1.00, 13.0, 12.0, 11.0, 2.0, 980.0),   # gap 1 < 2
        (600000, 0.95, 12.0, 11.0, 7.0, 1.0, 900.0),   # feasible
        (675000, 0.90, 12.0, 11.0, 7.0, 0.7, 890.0),   # lower damage but completion < 0.95
        (750000, 1.00, 10.5, 11.0, 7.0, 0.6, 880.0),   # too slow
        (825000, 1.00, 12.5, 12.0, 8.0, 1.0, 905.0),   # ties 600k on damage -> later wins
    ])
    out = select_checkpoint(summary, {"rule": "feasible_min_damage"})
    assert out["feasible"] and out["feasible_checkpoints"] == 2
    assert out["checkpoint"] == "model_0825000.zip"
    near = select_checkpoint(summary, {"rule": "near_best_min_damage", "tolerance": 0.02})
    assert near["checkpoint_steps"] in (0, 75000)  # the old rule's failure mode


def test_feasible_min_damage_falls_back_when_nothing_qualifies():
    summary = _summary([
        (0, 1.00, 14.9, 15.0, 15.0, 3.8, 996.0),
        (75000, 1.00, 13.0, 12.0, 11.0, 2.0, 980.0),
        (150000, 0.90, 12.0, 12.0, 7.0, 1.0, 900.0),
    ])
    out = select_checkpoint(summary, {"rule": "feasible_min_damage", "min_band_gap_mps": 2.0})
    assert not out["feasible"]
    assert out["checkpoint"] == "model_0075000.zip"  # highest completion, then lowest damage


def test_official_avoid_rate_ignores_grazes_up_to_ten_percent():
    import pandas as pd

    from scripts.evaluation.evaluate_pothole_policies import summarize_encounters

    rows = [dict(reached=True, event_kind="avoidable", family="dense_route", severity=1.0, contact=c, max_penetration=d,
                 first_entry_speed_mps=10.0) for c, d in ((True, 0.03), (True, 0.08), (True, 0.30), (False, 0.0))]
    out = summarize_encounters(pd.DataFrame(rows))
    assert out["avoidable_contact_rate"] == 0.75
    assert out["avoidable_contact_rate_tol05"] == 0.5
    assert out["avoidable_contact_rate_tol10"] == 0.25
    assert out["avoid_rate"] == 0.25
