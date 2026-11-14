"""CLI entry point. Run from the project root: python -m src.main."""

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Research Agent Loop skeleton")
    parser.parse_args()
    print("Research Agent Loop: skeleton ready; research execution is not implemented.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
