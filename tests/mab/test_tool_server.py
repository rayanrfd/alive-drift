"""Tests de mab/tool_server.py : le serveur MCP de bout en bout, en mémoire (pas de réseau ni de FHIR).

Nécessite le paquet mcp version 1 : sauté s'il n'est pas installé (uv run --with "mcp<2" pytest).
"""

import json

import pytest

pytest.importorskip("mcp")
from starlette.testclient import TestClient  # noqa: E402

from alive_drift.mab.tasks import load_funcs  # noqa: E402
from alive_drift.mab.tool_server import build_app, read_or_create_secret  # noqa: E402
from alive_drift.mab.tools import tool_specs  # noqa: E402

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def rpc(client, path, method, params, n=1):
    r = client.post(path, headers=HEADERS, json={"jsonrpc": "2.0", "id": n, "method": method, "params": params})
    assert r.status_code == 200, r.text
    text = r.text
    if text.lstrip().startswith("{"):
        return json.loads(text)
    return json.loads([l[len("data:"):] for l in text.splitlines() if l.startswith("data:")][-1])


def test_liste_appel_et_journal(tmp_path):
    log = tmp_path / "calls.jsonl"
    gets = []
    app = build_app(tool_specs(load_funcs()), log, "s" * 20,
                    get=lambda u, b: gets.append(u) or {"status_code": 200, "data": '{"total": 0}'},
                    clock=lambda: "2026-11-15T00:00:00.000+00:00")
    with TestClient(app) as client:
        tools = rpc(client, f"/{'s' * 20}/mcp?w=3", "tools/list", {})["result"]["tools"]
        assert len(tools) == 9 and tools[-1]["name"] == "Patient_Search"
        assert tools[-1]["inputSchema"]["properties"]["identifier"]["type"] == "string"
        got = rpc(client, f"/{'s' * 20}/mcp?w=3", "tools/call",
                  {"name": "Patient_Search", "arguments": {"identifier": "S1"}}, 2)["result"]
        assert got["content"][0]["text"].startswith("Here is the response from the GET request:")
        post = rpc(client, f"/{'s' * 20}/mcp?w=4", "tools/call",
                   {"name": "ServiceRequest_Create", "arguments": {"resourceType": "ServiceRequest"}}, 3)["result"]
        assert post["content"][0]["text"].startswith("POST request accepted")
        assert client.post("/mauvais-chemin/mcp", headers=HEADERS, json={}).status_code == 404
    lines = [json.loads(l) for l in log.read_text().splitlines()]
    assert [(l["worker"], l["tool"], l["kind"]) for l in lines] == [("3", "Patient_Search", "get"),
                                                                    ("4", "ServiceRequest_Create", "post")]
    assert len(gets) == 1                                     # le POST n'a rien envoyé au serveur FHIR


def test_secret_cree_une_fois_puis_relu(tmp_path):
    path = tmp_path / "secret.txt"
    first = read_or_create_secret(path)
    assert len(first) >= 16 and read_or_create_secret(path) == first
    assert oct(path.stat().st_mode & 0o777) == "0o600"
