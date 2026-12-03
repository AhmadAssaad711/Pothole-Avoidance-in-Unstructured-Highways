"""Render every clip of the project website and copy its figures into website/.

    python -m scripts.rendering.render_website_media [--workers 6] [--only NAME ...]

Clips are rendered with the final policy (arch_v1/A_gres_x2, validation-selected checkpoints): hand-built
scenes with scripts.evaluation.stress_pothole_decisions, held-out test routes with
scripts.rendering.render_pothole_episode (episode seeds as in the test evaluation, so a clip replays the
evaluated episode).  Figures are copied from artifacts/potholes/figures (render them first with their own
scripts).  Writes website/media/*.mp4 and website/figures/*.png.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
SITE = WORKSPACE / "website"
ARM = WORKSPACE / "artifacts" / "potholes" / "arch_v1" / "A_gres_x2"
SEED_CHECKPOINT = {0: "model_0450000.zip", 1: "model_0450000.zip", 2: "model_0525000.zip", 3: "model_0600000.zip",
                   4: "model_0600000.zip"}
NO_TRAFFIC = {"collision_penalty": None, "traffic_cbf": "off", "traffic_cbf_penalty": 0.0, "traffic_cbf_rear": "hard",
              "traffic_conflict_fraction": 0.0, "traffic_density_choices": None, "traffic_ego_guard": "off",
              "traffic_pothole_aware": False, "vehicles_count": 1}

# name: (seed, stress case, caption)
SCENES = {
    "highway_pothole_highway": (3, "transition_high", "highway, pothole, highway"),
    "pothole_then_traffic": (0, "handover_high", "pothole steering, then traffic"),
    "two_potholes": (3, "two_potholes_high", "two potholes in traffic"),
    "corridor_free": (3, "dilemma_free_high", "escape corridor free"),
    "corridor_occupied": (3, "dilemma_platoon_high", "escape corridor occupied"),
    "path_clears": (3, "clearing_high", "waiting for the swerve path to clear"),
    "boxed_in": (3, "boxed_medium", "boxed in"),
    "corridor_below": (3, "mirror_high", "free corridor below"),
    "oblique": (3, "oblique_high", "diagonal pothole"),
    "gap_thread": (3, "gap_thread_high", "through the gap between two potholes"),
    "three_potholes": (3, "three_potholes_high", "three potholes in traffic"),
    "overtaken": (3, "from_behind_high", "a faster car on the free side"),
    "band_follower": (0, "band_tail_high", "unavoidable band, car behind"),
}
# name: (seed, test route index, variant, episode seed, traffic, caption)
ROUTES = {
    "route_traffic_high": (3, 22, "high", 5000090, True, "28 vehicles"),
    "route_empty_high": (3, 22, "high", 5000090, False, "empty road"),
    "route_traffic_mixed": (3, 13, "mixed", 5000055, True, "28 vehicles"),
    "route1_low": (3, 1, "low", 5000004, True, "28 vehicles"),
    "route1_medium": (3, 1, "medium", 5000005, True, "28 vehicles"),
    "route1_high": (3, 1, "high", 5000006, True, "28 vehicles"),
    "route_traffic_mixed_b": (3, 31, "mixed", 5000127, True, "28 vehicles"),
    "route_traffic_medium": (3, 15, "medium", 5000061, True, "28 vehicles"),
}
FIGURES = {
    "architecture.png": "fig_system_architecture.png",
    "pothole_policy_route.png": "fig_route_example.png",
    "skill_share_transition.png": "fig_skill_transition_high.png",
    "handover.png": "fig_stress_gate_handover_high.png",
    "gate_contrast.png": "fig_gate_contrast.png",
    "gate_path_clears.png": "fig_gate_only_clearing_high.png",
}


def _scene(name: str, tmp: Path) -> str:
    seed, case, caption = SCENES[name]
    out = tmp / name
    cmd = [sys.executable, "-m", "scripts.evaluation.stress_pothole_decisions", "--run", str(ARM / f"run_pothole_full_s{seed}"),
           "--checkpoint", SEED_CHECKPOINT[seed], "--case", case, "--label", f"s{seed}", "--output-dir", str(out),
           "--title", f"seed {seed}: {caption}"]
    subprocess.run(cmd, cwd=WORKSPACE, check=True, capture_output=True)
    shutil.copyfile(out / f"{case}__s{seed}.mp4", SITE / "media" / f"{name}.mp4")
    return json.loads((out / f"{case}__s{seed}.json").read_text(encoding="utf-8"))["status"]


def _route(name: str, tmp: Path) -> str:
    seed, index, variant, episode_seed, traffic, caption = ROUTES[name]
    out = tmp / f"{name}.mp4"
    cmd = [sys.executable, "-m", "scripts.rendering.render_pothole_episode", "--run", str(ARM / f"run_pothole_full_s{seed}"),
           "--checkpoint", SEED_CHECKPOINT[seed], "--pool", "test", "--family", "dense_route", "--index", str(index),
           "--variant", variant, "--seed", str(episode_seed), "--scaling", "7", "--frame-every", "1",
           "--label", f"seed {seed}: {caption}", "--output", str(out)]
    if not traffic:
        cmd += ["--task-override", json.dumps(NO_TRAFFIC)]
    done = subprocess.run(cmd, cwd=WORKSPACE, check=True, capture_output=True, text=True)
    shutil.copyfile(out, SITE / "media" / f"{name}.mp4")
    return json.loads(done.stdout.strip().splitlines()[-1])["status"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="+", default=None, help="clip names to render (default: all)")
    a = ap.parse_args()
    (SITE / "media").mkdir(parents=True, exist_ok=True)
    (SITE / "figures").mkdir(parents=True, exist_ok=True)
    names = a.only or [*SCENES, *ROUTES]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=a.workers) as ex:
        jobs = {n: ex.submit(_scene if n in SCENES else _route, n, Path(tmp)) for n in names}
        for n, job in jobs.items():
            print(f"{n}: {job.result()}")
    for dst, src in FIGURES.items():
        shutil.copyfile(WORKSPACE / "artifacts" / "potholes" / "figures" / src, SITE / "figures" / dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
