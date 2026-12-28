"""Entrypoint for ``python -m api.perception`` / ``python -m sdk.perception``."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
