"""Git and source provenance for pothole-study manifests."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True
    ).stdout


def git_provenance(cwd: Path) -> dict[str, Any]:
    try:
        commit = _git(["rev-parse", "HEAD"], cwd).strip()
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd).strip()
        # Untracked (non-ignored) files count as dirty: new source that is not
        # committed changes what runs.  Generated artifacts are git-ignored.
        status = _git(["status", "--porcelain", "--untracked-files=all"], cwd)
        diff = _git(["diff", "HEAD"], cwd)
    except (OSError, subprocess.CalledProcessError) as error:  # pragma: no cover
        return {"git_commit": "unknown", "git_error": str(error), "git_dirty": True}
    lines = status.splitlines()
    untracked = [line[3:] for line in lines if line.startswith("??")]
    untracked_digest = hashlib.sha256()
    for relative in sorted(untracked):
        path = _resolve(cwd, relative)
        if path is not None and path.is_file():
            untracked_digest.update(relative.encode("utf-8"))
            untracked_digest.update(path.read_bytes())
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(lines),
        "git_dirty_files": [line[3:] for line in lines],
        "git_untracked_files": untracked,
        "git_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else "",
        "git_untracked_sha256": untracked_digest.hexdigest() if untracked else "",
    }


def _resolve(cwd: Path, relative: str) -> Path | None:
    """Map a ``git status`` path (relative to the repository root) to disk."""

    try:
        top = Path(_git(["rev-parse", "--show-toplevel"], cwd).strip())
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return None
    return top / relative.strip('"')


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_hashes(project_root: Path) -> dict[str, str]:
    files = sorted(PACKAGE_ROOT.glob("*.py"))
    extra = [
        project_root / "laneless highway env" / "lane_free_env.py",
        project_root / "scripts" / "common" / "ppo_cbf_env.py",
        project_root / "scripts" / "common" / "ppo_observation_variants.py",
        project_root / "scripts" / "common" / "projected_ppo_cbf.py",
        project_root / "src" / "saferl" / "rewards.py",
    ]
    hashes = {}
    for path in [*files, *extra]:
        if path.exists():
            hashes[str(path.relative_to(project_root)).replace("\\", "/")] = file_sha256(path)
    return hashes


def environment_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "torch", "stable_baselines3", "gymnasium", "highway_env"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # pragma: no cover
            versions[name] = "unavailable"
    return versions
