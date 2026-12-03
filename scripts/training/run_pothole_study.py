"""Launch the arm x seed matrix of the pothole study as parallel processes.

Each (arm, seed) is one ``scripts.training.run_pothole_ppo`` process with the
deterministic run name ``run_pothole_<arm>_s<seed>`` under ``--output-root``.
A complete run is skipped, an interrupted run (manifest status ``running`` or
``interrupted`` with checkpoints) is resumed, and a missing run is started.
Logs go to ``<output-root>/logs/``.

Example::

    python -m scripts.training.run_pothole_study \
        --output-root artifacts/potholes/study_v1 --seeds 0 1 2 --max-parallel 12
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
ARMS = ("highway_only", "severity_blind", "speed_neutral", "full")


def run_state(run_dir: Path) -> str:
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        return "missing"
    status = json.loads(manifest.read_text(encoding="utf-8")).get("status")
    if status == "complete":
        return "complete"
    if any((run_dir / "checkpoints").glob("model_*.zip")):
        return "resumable"
    return "broken"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-parallel", type=int, default=12)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    queue = []
    for seed in args.seeds:
        for arm in args.arms:
            name = f"run_pothole_{arm}_s{seed}"
            run_dir = root / name
            state = run_state(run_dir)
            if state == "complete":
                print(f"[study] {name}: complete, skipped", flush=True)
                continue
            if state == "broken":
                raise SystemExit(f"{run_dir} exists without checkpoints or manifest; inspect it")
            command = [sys.executable, "-m", "scripts.training.run_pothole_ppo"]
            if state == "resumable":
                command += ["--resume", str(run_dir)]
            else:
                command += ["--arm", arm, "--seed", str(seed), "--output-root", str(root), "--run-name", name]
                if args.protocol is not None:
                    command += ["--protocol", str(args.protocol)]
            queue.append((name, state, command))
    for name, state, command in queue:
        print(f"[study] {name}: {state} -> {' '.join(command[2:])}", flush=True)
    if args.dry_run:
        return 0
    running: list[tuple[str, subprocess.Popen, object]] = []
    failures = []
    while queue or running:
        while queue and len(running) < args.max_parallel:
            name, _state, command = queue.pop(0)
            log = (root / "logs" / f"{name}.log").open("a", encoding="utf-8")
            running.append((name, subprocess.Popen(command, cwd=str(WORKSPACE), stdout=log,
                                                   stderr=subprocess.STDOUT), log))
        time.sleep(5.0)
        for item in list(running):
            name, process, log = item
            if process.poll() is not None:
                log.close()
                running.remove(item)
                print(f"[study] {name}: exit {process.returncode}", flush=True)
                if process.returncode:
                    failures.append(name)
    if failures:
        print(f"[study] failed runs: {failures}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
