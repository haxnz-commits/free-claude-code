"""Lightweight entry points for installed Free Claude Code commands."""

import sys
from collections.abc import Sequence

from free_claude_code.core.version import package_version


def serve(argv: Sequence[str] | None = None) -> None:
    """Start the FastAPI server (registered as ``fcc-server``)."""
    if _print_version_if_requested(argv):
        return

    # Keep the server composition root off metadata-only command paths.
    from free_claude_code.cli.commands import serve as run_server

    args = sys.argv[1:] if argv is None else argv
    run_server(console_logging="--auto-started" not in args)


def _print_version_if_requested(argv: Sequence[str] | None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    if "--version" not in args:
        return False
    print(f"free-claude-code {package_version()}")
    return True


def doctor(argv: Sequence[str] | None = None) -> None:
    """Print and copy a local diagnostic report (registered as ``fcc-doctor``)."""
    if _print_version_if_requested(argv):
        return
    from free_claude_code.cli.doctor import main

    main(argv)


def provider(argv: Sequence[str] | None = None) -> int:
    """Manage providers (registered as ``fcc-provider``)."""
    if _print_version_if_requested(argv):
        return 0

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("help", "-h", "--help"):
        _print_provider_help()
        return 0

    subcommand = args[0]
    from free_claude_code.config.loader import get_settings

    settings = get_settings()
    runtime_manager = None

    try:
        if subcommand == "list":
            return provider_list(settings, runtime_manager)
        elif subcommand == "models":
            return provider_models(settings)
        elif subcommand == "failover":
            return provider_failover(settings)
        else:
            print(f"Unknown subcommand: {subcommand}")
            _print_provider_help()
            return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _print_provider_help() -> None:
    print("""Provider Management Commands:
  fcc-provider list       - List all providers with status
  fcc-provider models     - List all models (requires running server)
  fcc-provider failover   - Show failover chains
  fcc-provider help       - Show this help""")


# Import the command functions
from free_claude_code.cli.commands import (
    provider_list,
    provider_models,
    provider_failover,
)