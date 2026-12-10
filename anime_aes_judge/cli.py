"""Command-line entry points, imported lazily by task."""

import argparse
from importlib import import_module
import sys

from . import __version__

_COMMANDS = {
    "score": ("scorer", "Score images with the standalone ensemble"),
    "gallery": ("gallery", "Build an offline review gallery"),
    "evaluate": ("evaluate", "Analyze feedback, labels, or score parity"),
    "download": ("downloader", "Download, verify, or locate model assets"),
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="anime-aes-judge", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, (_, description) in _COMMANDS.items():
        commands.add_parser(name, help=description)
    if not args:
        parser.print_help()
        return 0
    if args[0] not in _COMMANDS:
        parser.parse_args(args)
        return 0
    module = import_module(f".{_COMMANDS[args[0]][0]}", __package__)
    result = module.main(args[1:])
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
