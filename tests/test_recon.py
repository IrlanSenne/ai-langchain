"""Fast tests: no network, no nmap and no LLM needed."""

import argparse

import pytest
from langgraph.graph import END

from recon_agent import graph
from recon_agent.cli import valid_target
from recon_agent.tools.nmap import parse_open_ports
from recon_agent.tools.smb import list_share_files, parse_shares


class FakeAgent:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, _input, context):
        message = type("Message", (), {"content": f"{self.answer} on {context.target}"})
        return {"messages": [message]}


def test_parse_open_ports_ignores_closed_and_filtered():
    output = "22/tcp open  ssh\n80/tcp closed http\n443/tcp filtered https\n445/tcp open  smb\n"
    assert parse_open_ports(output) == [22, 445]


def test_parse_shares_drops_smb1_noise():
    output = "Disk|public|Files\nReconnecting with SMB1\nIPC|IPC$|IPC Service\n"
    assert parse_shares(output) == "Disk|public|Files\nIPC|IPC$|IPC Service"


@pytest.mark.parametrize(
    ("ports", "expected"),
    [([], END), ([22], "report"), ([139, 445], ["smb"]), ([21, 22, 445], ["ftp", "smb"])],
)
def test_route(ports, expected):
    assert graph.route({"ports": ports}) == expected


@pytest.mark.parametrize("target", ["-oN", "a;id", "", "a b"])
def test_invalid_targets_are_rejected(target):
    with pytest.raises(argparse.ArgumentTypeError):
        valid_target(target)


def test_llm_cannot_see_the_target():
    assert set(list_share_files.tool_call_schema.model_json_schema()["properties"]) == {"share"}


def test_parallel_findings_reach_the_report(monkeypatch):
    prompts = []

    class FakeModel:
        def invoke(self, prompt):
            prompts.append(prompt)
            return type("Message", (), {"content": "done"})

    monkeypatch.setattr(graph, "scan_ports", lambda target: [21, 445])
    monkeypatch.setattr(graph, "detect_services", lambda target, ports: "nmap output")
    monkeypatch.setattr(graph, "build_smb_agent", lambda: FakeAgent("shares"))
    monkeypatch.setattr(graph, "build_ftp_agent", lambda: FakeAgent("files"))
    monkeypatch.setattr(graph, "get_model", FakeModel)

    result = graph.build_graph().invoke({"target": "10.0.0.1"})

    assert result["report"] == "done"
    assert len(result["findings"]) == 2
    assert "shares on 10.0.0.1" in prompts[0] and "files on 10.0.0.1" in prompts[0]
