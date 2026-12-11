"""Make ``python -m eval.run`` work."""

from __future__ import annotations

from eval.run import main

if __name__ == "__main__":
    raise SystemExit(main())
