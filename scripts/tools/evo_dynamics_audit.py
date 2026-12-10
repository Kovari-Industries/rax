"""Audit one closed ROS 2 MCAP on disk."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rax.operator.dynamics_audit import audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap", type=Path)
    print(json.dumps(audit(parser.parse_args().mcap), indent=2, allow_nan=False))
