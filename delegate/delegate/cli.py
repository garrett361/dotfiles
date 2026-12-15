"""Commands; output is rendered through prompts/."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog="dg")


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0
