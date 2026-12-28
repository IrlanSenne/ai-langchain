"""Recon agent (LangGraph): the LLM decides which nmap tool to call and when.

    START -> agent -> (tool call?) -> tools -> agent -> ... -> END

Usage:  uv run examples/simple_agent.py [target]
Default target: scanme.nmap.org (Nmap's official, authorized test host).
Only run this against systems you are authorized to test (labs / HTB).
"""

import re
import subprocess
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

load_dotenv()

# The target comes from you, never from the LLM: it can't scan another host.
TARGET = sys.argv[1] if len(sys.argv) > 1 else "scanme.nmap.org"


def nmap(*args: str) -> str:
    proc = subprocess.run(
        ["nmap", "-Pn", *args, TARGET], capture_output=True, text=True, timeout=1800
    )
    return proc.stdout or proc.stderr


@tool
def scanports() -> str:
    """TCP scan of the target's top 1000 ports; returns the open ports as CSV."""
    output = nmap("-T4", "--top-ports", "1000")
    ports = re.findall(r"^(\d+)/tcp\s+open", output, re.MULTILINE)
    return ",".join(ports) or "no open ports"


@tool
def getservices(ports: str) -> str:
    """Service/version detection on the target's open ports (CSV, e.g. "22,80")."""
    if not re.fullmatch(r"\d+(,\d+)*", ports):
        return "invalid ports: use CSV, e.g. 22,80"
    return nmap("-sV", "-sC", "-p", ports)


# create_agent builds the LangGraph graph (agent <-> tools loop) for us.
agent = create_agent(
    model=ChatOllama(model="qwen3:4b-instruct", temperature=0),
    tools=[scanports, getservices],
)


def main():
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", TARGET):
        sys.exit(f"invalid target: {TARGET!r}")

    prompt = (
        f"Do recon on {TARGET}: find the open ports, then detect their services. "
        "Finish with a short summary of port, service and version."
    )
    print(f"Scanning {TARGET}...", flush=True)
    result = agent.invoke({"messages": [("user", prompt)]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
