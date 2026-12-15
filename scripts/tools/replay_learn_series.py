"""Check an Evo policy against each observe frame in a closed learn series."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rax.operator.learn import _build_trial_snapshot, _validate_revised_policy


def replay_series(session: Path, bundle: Path) -> list[dict]:
    """Rebuild snapshots from captured feedback, ignoring any obsolete snapshot files."""
    trials = sorted((session / "agent-workspace").glob("learn-trial-*"))
    if not trials or not (session / "learn-summary.json").is_file():
        raise ValueError("Expected a completed learn series with per-trial evidence")
    reports = []
    for trial in trials:
        with tempfile.TemporaryDirectory(prefix="rax-replay-") as tmp:
            out = Path(tmp)
            for trace in sorted(trial.glob("episode-*/trace.json")):
                if not trace.is_symlink() and not trace.parent.is_symlink():
                    (out / trace.parent.name).mkdir()
                    shutil.copy2(trace, out / trace.parent.name / "trace.json")
            frames = trial / "runtime" / "frames"
            dirs = [f for f in frames.glob("*") if f.is_dir() and not f.is_symlink() and not (f / "meta.json").is_symlink()]
            snapshot = _build_trial_snapshot(session, out, dirs)
            validation = _validate_revised_policy(bundle, snapshot, physical=True)
            reports.append({"trial": trial.name, **validation})
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    rows = replay_series(args.session.resolve(), args.bundle.resolve())
    print(json.dumps(rows, indent=2, allow_nan=False))
    sys.exit(0 if all(r["ok"] for r in rows) else 1)
