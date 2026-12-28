"""SMB tools (read-only, anonymous session)."""

import re

from langchain.tools import ToolRuntime, tool

from recon_agent.shell import run
from recon_agent.state import ReconContext


def parse_shares(output: str) -> str:
    """Keep only the share lines; smbclient also prints SMB1 noise that confuses the LLM."""
    return "\n".join(re.findall(r"^(?:Disk|IPC|Printer)\|.*$", output, re.MULTILINE))


@tool
def list_shares(runtime: ToolRuntime[ReconContext]) -> str:
    """List the SMB shares visible to an anonymous user (one per line: type|name|comment)."""
    output = run("smbclient", "-N", "-g", "-L", f"//{runtime.context.target}")
    return parse_shares(output) or output


@tool
def list_share_files(share: str, runtime: ToolRuntime[ReconContext]) -> str:
    """List the files at the root of one SMB share, anonymously. Example: share="public"."""
    if not re.fullmatch(r"[\w.$ -]+", share):
        return "error: invalid share name"
    return run("smbclient", "-N", f"//{runtime.context.target}/{share}", "-c", "ls")
