import os
import sys
from pathlib import Path


def _reexec_with_x11_glfw() -> None:
    """Restart once so X11 GLFW is selected before package import loads glfw."""
    if os.environ.get("MICRODUCK_GLFW_READY") == "1":
        return
    live = "train-live" in sys.argv or "--live" in sys.argv
    if not live:
        return
    os.environ["MICRODUCK_GLFW_READY"] = "1"
    os.environ["PYGLFW_LIBRARY_VARIANT"] = "x11"
    if not os.environ.get("PYGLFW_LIBRARY"):
        for cand in Path(sys.prefix).glob("lib/python*/site-packages/glfw/x11/libglfw.so"):
            os.environ["PYGLFW_LIBRARY"] = str(cand)
            break
    os.execvpe(
        sys.executable,
        [sys.executable, "-m", "mjlab_microduck.research_baseline", *sys.argv[1:]],
        os.environ,
    )


if __name__ == "__main__":
    _reexec_with_x11_glfw()
    from mjlab_microduck.research_baseline.cli import main

    main()
