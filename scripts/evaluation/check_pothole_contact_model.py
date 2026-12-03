"""Run the deterministic pothole contact-model checks and write a report.

Covers: a pothole between the wheel tracks, a one-side hit with separate
front and rear entries, a glancing pass, a full-frame crossing with both end
points outside, a rotated ellipse, a clean road, a multi-frame overlap
counted once, severity scaling, speed scaling and the 100 Hz vs 500 Hz
physics-resolution comparison in the real environment.

Example::

    python -m scripts.evaluation.check_pothole_contact_model \
        --output artifacts/potholes/contact_checks_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "src"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from saferl.artifacts import write_json_atomic  # noqa: E402
from saferl.potholes.checks import check_physics_resolution, run_unit_checks  # noqa: E402
from saferl.potholes.provenance import git_provenance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fine-hz", type=int, default=500)
    parser.add_argument("--tolerance", type=float, default=0.01)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    records = run_unit_checks()
    records.append(check_physics_resolution(fine_hz=args.fine_hz, tolerance=args.tolerance,
                                            project_root=WORKSPACE))
    report = {"passed": all(r["passed"] for r in records), "checks": records,
              "source": git_provenance(WORKSPACE)}
    write_json_atomic(args.output, report)
    for record in records:
        print(f"{'PASS' if record['passed'] else 'FAIL'}  {record['check']}")
    print(json.dumps({"passed": report["passed"], "output": str(args.output)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
