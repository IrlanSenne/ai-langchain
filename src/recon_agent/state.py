"""Data that flows through the graph, and what the tools can see."""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict


class ReconState(TypedDict, total=False):
    target: str
    ports: list[int]
    services: str
    # Specialists run in parallel: operator.add merges their lists.
    findings: Annotated[list[str], operator.add]
    report: str


@dataclass(frozen=True)
class ReconContext:
    """Passed to the tools at runtime. The LLM never sees or chooses the target."""

    target: str
