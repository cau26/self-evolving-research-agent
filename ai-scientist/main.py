"""Application entry point.

Command-line entry for the AI Scientist. Wires up the research loop and starts
a run from a user-provided request. In Phase 1 the pipeline is not implemented,
so invoking a run surfaces a clear ``NotImplementedError`` rather than
simulating results.

Usage:
    python main.py "your research request here"
"""

from __future__ import annotations

import sys

from core.research_loop import ResearchLoop


def main(argv: list[str] | None = None) -> int:
    """Run the research loop from the command line.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = argv if argv is not None else sys.argv[1:]
    user_input = args[0] if args else ""

    if not user_input:
        print('Usage: python main.py "your research request here"')
        return 1

    loop = ResearchLoop()
    try:
        loop.run(user_input)
    except NotImplementedError as exc:
        print(f"[Phase 1 skeleton] Research loop is not implemented yet: {exc}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
