"""Recon pipeline: nmap -> services -> structured JSON produced by an LLM.

Usage:  uv run main.py [target]
Default target: scanme.nmap.org (Nmap's official, authorized test host).
Only run this against systems you are authorized to test (labs / HTB).
"""

import re
import subprocess
import sys

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

load_dotenv()


@tool
def scanports(target: str) -> str:
    """Full TCP port scan (all 65535 ports) with nmap; returns the open ports as CSV."""
    proc = subprocess.run(
        ["nmap", "-Pn", "-T4", "-p-", target],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    ports = re.findall(r"^(\d+)/tcp\s+open", proc.stdout, re.MULTILINE)
    return ",".join(ports)


@tool
def getservices(target: str, ports: str) -> str:
    """Service/version detection (nmap -sV -sC) on the given CSV ports of the target."""
    if not ports:
        return "no open ports"
    proc = subprocess.run(
        ["nmap", "-Pn", "-sV", "-sC", "-p", ports, target],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    return proc.stdout


# Accepts a dotted IPv4 address or a hostname.
_TARGET = re.compile(r"^(?:\d{1,3}(?:\.\d{1,3}){3}|[a-zA-Z0-9.-]+)$")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "scanme.nmap.org"
    if not _TARGET.match(target):
        sys.exit(f"invalid target: {target!r}")

    # 1. port scan -> store the open ports
    ports = scanports.invoke({"target": target})
    print(f"[+] open ports on {target}: {ports or 'none'}")

    # 2. service/version detection on those ports
    scan_result = getservices.invoke({"target": target, "ports": ports})

    # 3. the LLM turns the raw scan output into structured JSON
    summary_template = """
    From the scan result below, return ONLY a JSON array (no extra text).
    Each item must have the fields: port, state (open/closed/filtered), service, version.

    Scan result:
    {scan_result}
    """
    summary_prompt_template = ChatPromptTemplate.from_template(summary_template)

    llm = ChatOllama(temperature=0, model="gemma3:4b")
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"scan_result": scan_result})
    print(response.content)


if __name__ == "__main__":
    main()
