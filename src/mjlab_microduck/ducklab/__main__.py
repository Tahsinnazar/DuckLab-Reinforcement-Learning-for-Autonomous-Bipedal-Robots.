"""DuckLab server entry: python -m mjlab_microduck.ducklab"""

from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="DuckLab research dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    import uvicorn

    uvicorn.run(
        "mjlab_microduck.ducklab.app:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
