"""FTP tools (read-only, anonymous login)."""

from langchain.tools import ToolRuntime, tool

from recon_agent.shell import run
from recon_agent.state import ReconContext


@tool
def list_anonymous_ftp(runtime: ToolRuntime[ReconContext]) -> str:
    """Try an anonymous FTP login and list the files at the root."""
    url = f"ftp://{runtime.context.target}/"
    output = run("curl", "-sS", "--max-time", "30", "--user", "anonymous:anonymous", url)
    return output or "anonymous login allowed, but the directory is empty"
