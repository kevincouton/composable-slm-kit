#!/usr/bin/env python3
"""Offline repository consistency gate for catalog, status, and proof records."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cli.slmcompose import UserError, validate_repository


def main() -> int:
    try:
        validate_repository(ROOT)
    except (UserError, OSError, UnicodeError) as error:
        print(f"quality gate: error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "verified"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
