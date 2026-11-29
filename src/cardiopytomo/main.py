"""Entry point of CardioPyTomo.

Phase 0 only provides the command line skeleton (``--version``); Phase 2 starts the Qt application here.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from cardiopytomo import __version__
from cardiopytomo.config import APP_ID, APP_NAME, DISCLAIMER


def build_parser() -> argparse.ArgumentParser:
    """Builds the command line parser.

    Returns:
        argparse.ArgumentParser: The parser of the ``cardiopytomo`` command.
    """
    parser = argparse.ArgumentParser(
        prog=APP_ID,
        description=f"{APP_NAME}: SPECT reconstruction and cardiac reorientation. {DISCLAIMER}",
        formatter_class=argparse.RawDescriptionHelpFormatter,  # never wrap the disclaimer
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__} — {DISCLAIMER}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs CardioPyTomo.

    Args:
        argv: Command line arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        int: The process exit code.
    """
    build_parser().parse_args(argv)
    print(f"{APP_NAME} {__version__} — {DISCLAIMER}")
    print("The graphical interface is not available yet (development Phase 2).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
