"""The single place where external commands are executed."""

import subprocess


def run(*cmd: str, timeout: int = 60) -> str:
    """Run a command without a shell and return its output (or the error, as text)."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return f"error: {cmd[0]} is not installed"
    except subprocess.TimeoutExpired:
        return f"error: {cmd[0]} timed out after {timeout}s"
    return (proc.stdout + proc.stderr).strip()
