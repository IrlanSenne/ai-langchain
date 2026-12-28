# AI Security: Recon Agent

A recon agent built with **LangGraph** and **LangChain** that runs on a **local LLM** (Ollama).
A `StateGraph` controls the workflow, and one `create_agent` specialist handles each service.

> Only run it against systems you are authorized to test (labs, HTB, your own machines).

## How it works

```mermaid
graph LR
    START([start]) --> scan[scan<br/>nmap, no LLM]
    scan -->|445 / 139| smb[SMB agent]
    scan -->|21| ftp[FTP agent]
    scan -->|other ports| report
    scan -->|no open ports| END([end])
    smb --> report[report<br/>LLM]
    ftp --> report
    report --> END
```

- **Code where the step is fixed, LLM where there is a decision.** The port scan is plain Python.
- **Specialists run in parallel**, each with its own tools and a clean conversation.
- **The LLM never chooses the target.** Tools receive it through the runtime context.
- **Read-only tools**, executed without a shell and with validated arguments.

## Project structure

```
src/recon_agent/
├── cli.py        # command line
├── graph.py      # StateGraph: nodes, routing, report
├── agents.py     # create_agent specialists and their prompts
├── state.py      # graph state and runtime context
├── shell.py      # the only place that runs external commands
└── tools/        # one module per service (nmap, smb, ftp)
tests/            # no network, nmap or LLM needed
examples/         # simple_agent.py: the first single-agent version
```

## Usage

Requires [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), `nmap`, `smbclient` and `curl`.

```bash
ollama pull qwen3:4b-instruct
uv sync
cp .env.example .env      # optional: LangSmith tracing, another model
uv run recon <target>
uv run pytest
```

With `LANGSMITH_TRACING=true`, the target and tool outputs are sent to LangSmith's cloud.

## Adding a service

1. Create the tools in `tools/<service>.py`.
2. Create the specialist in `agents.py`.
3. In `graph.py`, add its ports to `SPECIALISTS` and register the node and its edges.
