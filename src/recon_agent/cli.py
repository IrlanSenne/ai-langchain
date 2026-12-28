"""Command line: uv run recon <target>"""

import argparse
import re

from dotenv import find_dotenv, load_dotenv

from recon_agent.graph import build_graph


def valid_target(value: str) -> str:
    # Must start with a letter or digit, so it can never be read as an nmap option.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", value):
        raise argparse.ArgumentTypeError(f"invalid target: {value!r}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="recon", description="AI recon agent")
    parser.add_argument("target", type=valid_target, help="IP or hostname you may test")
    args = parser.parse_args()

    load_dotenv(find_dotenv(usecwd=True))
    print(f"Scanning {args.target}...", flush=True)
    result = build_graph().invoke({"target": args.target})
    print(result.get("report") or "No open ports found.")
