"""LLM specialists, built with create_agent. Each one only gets its own tools."""

import os

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from recon_agent.state import ReconContext
from recon_agent.tools.ftp import list_anonymous_ftp
from recon_agent.tools.smb import list_share_files, list_shares

RULES = (
    "Use your tools before answering. Report only what the tool output shows; "
    "never invent results. Answer in at most 5 short bullet points."
)


def get_model() -> ChatOllama:
    return ChatOllama(model=os.getenv("RECON_MODEL", "qwen3:4b-instruct"), temperature=0)


def build_smb_agent():
    return create_agent(
        model=get_model(),
        tools=[list_shares, list_share_files],
        system_prompt=(
            "You enumerate SMB. Follow these steps:\n"
            "1. Call list_shares.\n"
            "2. For EVERY Disk share whose name does not end with $, call "
            "list_share_files with that name. Do not answer before doing this.\n"
            f"3. Report the shares, and the files or the access error of each.\n{RULES}"
        ),
        context_schema=ReconContext,
        name="smb_agent",
    )


def build_ftp_agent():
    return create_agent(
        model=get_model(),
        tools=[list_anonymous_ftp],
        system_prompt=f"You enumerate FTP. Check whether anonymous login works. {RULES}",
        context_schema=ReconContext,
        name="ftp_agent",
    )
