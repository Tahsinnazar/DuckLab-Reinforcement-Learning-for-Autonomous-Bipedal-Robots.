"""CLI dispatcher for research_baseline commands."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="research_baseline")
    p.add_argument(
        "command",
        choices=[
            "train-baseline",
            "train-fast-reset",
            "train-live",
            "eval-pretrained",
            "eval-checkpoint",
            "resume",
            "compare",
            "train",
        ],
    )
    args, rest = p.parse_known_args(argv)
    cmd = args.command
    if cmd == "train-baseline":
        sys.argv = ["train", "--experiment", "A", *rest]
        from mjlab_microduck.research_baseline.train import main as train_main

        train_main()
    elif cmd == "train-fast-reset":
        sys.argv = ["train", "--experiment", "B", "--fallen-timeout", "0.5", *rest]
        from mjlab_microduck.research_baseline.train import main as train_main

        train_main()
    elif cmd == "train-live":
        sys.argv = ["train", "--live", *rest]
        from mjlab_microduck.research_baseline.glfw_backend import prefer_x11_glfw

        prefer_x11_glfw()
        from mjlab_microduck.research_baseline.train import main as train_main

        train_main()
    elif cmd == "eval-pretrained":
        sys.argv = ["eval", *rest]
        from mjlab_microduck.research_baseline.eval import main as eval_main

        eval_main()
    elif cmd == "eval-checkpoint":
        sys.argv = ["eval", *rest]
        from mjlab_microduck.research_baseline.eval import main as eval_main

        eval_main()
    elif cmd == "resume":
        sys.argv = ["train", *rest]
        from mjlab_microduck.research_baseline.train import main as train_main

        train_main()
    elif cmd == "compare":
        sys.argv = ["compare", *rest]
        from mjlab_microduck.research_baseline.compare import main as compare_main

        compare_main()
    elif cmd == "train":
        sys.argv = ["train", *rest]
        from mjlab_microduck.research_baseline.train import main as train_main

        train_main()


if __name__ == "__main__":
    main()
