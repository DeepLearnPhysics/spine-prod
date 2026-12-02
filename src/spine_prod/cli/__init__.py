"""One command for submission, campaign control, and production utilities."""

import argparse
import importlib
import sys

from spine_prod import require_python
from spine_prod.version import __version__

COMMANDS = {
    "submit": ("cli.submit", "Submit jobs or a staged pipeline"),
    "continue": ("cli.continue_training", "Inspect or control a continuation campaign"),
    "update": ("cli.update_continuation", "Update future campaign allocations"),
    "cache": ("cli.cache_archive", "Archive or restore cached data"),
    "preload": ("cli.preload_downloads", "Download assets referenced by configs"),
    "logs": ("cli.logs", "Pull lightweight training artifacts with rsync"),
    "paths": ("cli.paths", "Show the installed configuration and pipeline directory"),
    "stop": ("cli.stop", "Gracefully finish a running training job"),
}
INTERNAL = {
    "_runtime": "continuation.runtime",
    "_distributed": "distributed",
    "_check-version": "cli.check_spine_version",
    "_service": "cli.continuation_service",
}


def main():
    """Dispatch lazily so compute helpers do not import host dependencies."""
    argv = sys.argv[1:]
    command = argv[0] if argv else None
    # Submission flags are also accepted directly: sprod --config ...
    if (
        command
        and command.startswith("-")
        and command not in ("-h", "--help", "--version")
    ):
        command = "submit"
        argv.insert(0, command)
    modules = {key: value[0] for key, value in COMMANDS.items()}
    modules.update(INTERNAL)
    if command in modules:
        require_python((3, 9) if command in INTERNAL or command == "cache" else (3, 10))
        original = sys.argv
        try:
            sys.argv = [f"sprod {command}", *argv[1:]]
            return importlib.import_module("spine_prod." + modules[command]).main()
        finally:
            sys.argv = original
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        subparsers.add_parser(name, help=description)
    parser.parse_args(argv)
