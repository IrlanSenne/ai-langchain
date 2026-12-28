"""nmap scans: plain functions, because they always run (no LLM decision)."""

import re

from recon_agent.shell import run


def parse_open_ports(output: str) -> list[int]:
    return [int(p) for p in re.findall(r"^(\d+)/tcp\s+open\s", output, re.MULTILINE)]


def scan_ports(target: str, top_ports: int = 1000) -> list[int]:
    output = run("nmap", "-Pn", "-T4", "--top-ports", str(top_ports), target, timeout=600)
    if "Nmap done" not in output:
        raise RuntimeError(f"port scan failed: {output}")
    return parse_open_ports(output)


def detect_services(target: str, ports: list[int]) -> str:
    csv = ",".join(map(str, ports))
    return run("nmap", "-Pn", "-sV", "-sC", "-p", csv, target, timeout=600)
