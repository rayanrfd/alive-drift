"""Tests de mab/tool_loop.py : campagne MedAgentBench avec outils, sans réseau, ni Alive, ni FHIR.

Le faux Alive joue l'agent : pour chaque run, il retrouve la tâche dans le message, « appelle »
les outils comme le ferait Alive à travers notre serveur MCP (en écrivant dans le journal du
serveur, avec le worker de l'adresse du connecteur demandé), puis répond.
"""

import copy
import json
import threading
import time

import httpx

from alive_drift.mab.grade import load_cases, load_runs
from alive_drift.mab.loop import COMPLETED, INVALID_ACTION
from alive_drift.mab.tasks import load_funcs, load_tasks, tasks_fingerprint
from alive_drift.mab.tool_loop import CONNECTOR, main
from alive_drift.mab.tools import call_tool, tool_specs, tools_fingerprint
from test_check import REAL_RUN

MODEL = REAL_RUN["model"]["requested"]
SPECS = {s.name: s for s in tool_specs(load_funcs())}
TASKS = {t.instruction: t for t in load_tasks()}
ENTRY = {"room": "th-T", "deployment": "dp-T", "model": MODEL, "reasoning_effort": "none",
         "system_prompt": "", "tools": "mcp:medagentbench"}


def now():
    from alive_drift.mab.tool_loop import now_ms
    return now_ms()


class FakeAlive:
    def __init__(self, log, behaviour=None):
        self.log, self.n, self.lock = log, 0, threading.Lock()
        self.behaviour = behaviour or {}           # task_id -> "invalid" | "no_tools" | "reject" | "down" | "post"
        self.connectors, self.bodies = [], []

    def write(self, worker, spec, args, unreachable=False):
        _, record = call_tool(SPECS[spec], args, get=lambda u, b: {"status_code": 200, "data": "{}"})
        if unreachable:
            record["unreachable"] = True
        with self.lock, open(self.log, "a") as f:
            f.write(json.dumps({"at": now(), "worker": worker, **record}) + "\n")

    def handler(self, request):
        path = request.url.path.removeprefix("/api/v1")
        if request.method == "GET" and path == "/threads/th-T":
            return httpx.Response(200, json={"id": "th-T", "workspace_id": "ws-T"})
        if request.method == "POST" and path == "/workspaces/ws-T/connectors":
            body = json.loads(request.content)
            self.connectors.append(body)
            return httpx.Response(200, json={"id": "ci-x", "name": body["name"], "status": "installed",
                                             "created": True, "oauth_required": False})
        body = json.loads(request.content)
        self.bodies.append(body)
        worker = body["connectors"][0].removeprefix("mab-w")
        task = TASKS[body["input"].split("Question: ", 1)[1]]
        what = self.behaviour.get(task.id)
        content = f'FINISH(["{task.id}"])'
        if what != "no_tools":
            time.sleep(0.02)
            self.write(worker, "Patient_Search", {"identifier": task.id}, unreachable=what == "down")
            time.sleep(0.02)
        if what == "post":
            self.write(worker, "ServiceRequest_Create", {"resourceType": "ServiceRequest", "note": task.id})
        if what == "invalid":
            content = f"The patient is {task.id}"
        if what == "no_tools":
            content = "I cannot call tools from here."
        with self.lock:
            self.n += 1
            n = self.n
        run = copy.deepcopy(REAL_RUN)
        run.update(id=f"mg-a{n}", parent_id=f"mg-u{n}", execution_id=f"ex-{n}", content=content)
        run["model"]["served"][0]["calls"] = 3
        if what == "reject":
            run["model"]["served"][0]["model"] = "google/gemini-3.1-flash-lite"
        return httpx.Response(200, json=run)


def mcp_ok():
    tools = [{"name": s} for s in SPECS]
    sse = "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": tools}}) + "\n\n"
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse)))


def cli(alive, tmp_path, *argv, mcp_http=None):
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"T": ENTRY, "F": {k: v for k, v in ENTRY.items() if k != "tools"}}))
    (tmp_path / "secret.txt").write_text("s" * 24)
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n")
    args = [*argv, "--configs", str(configs), "--tunnel", "https://t.trycloudflare.com",
            "--secret-file", str(tmp_path / "secret.txt")]
    if argv[0] == "run":
        args += ["--calls-log", str(alive.log)]
    return main(args, transport=httpx.MockTransport(alive.handler), mcp_http=mcp_http or mcp_ok(),
                server_ok=lambda base: True, sleep=lambda s: None, env_file=env)


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def test_campagne_en_parallele_chaque_appel_a_sa_tache(tmp_path):
    alive = FakeAlive(tmp_path / "calls.jsonl", {"task2_1": "post", "task3_1": "invalid"})
    out = tmp_path / "T.jsonl"
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--per-type", "1", "--workers", "3") == 0
    recs = {r["task_id"]: r for r in lines(out)}
    assert len(recs) == 10
    for tid, r in recs.items():                     # aucun appel d'une autre tâche, même en parallèle
        assert [c["arguments"].get("identifier") or c["arguments"].get("note") for c in r["calls"]] == \
               ([tid, tid] if tid == "task2_1" else [tid])
        assert r["connector"] == CONNECTOR.format(r["worker"]) and r["fingerprint"] == tools_fingerprint()
    assert recs["task1_1"]["status"] == COMPLETED and recs["task1_1"]["result"] == '["task1_1"]'
    assert recs["task3_1"]["status"] == INVALID_ACTION and recs["task3_1"]["result"] is None
    history = recs["task2_1"]["history"]
    assert history[0]["content"].startswith("You are an expert in using FHIR functions")
    assert history[3]["content"].startswith("POST ") and "POST request accepted" in history[4]["content"]
    assert {b["connectors"][0] for b in alive.bodies} <= {"mab-w1", "mab-w2", "mab-w3"}
    assert all(b["parent_id"] is None for b in alive.bodies)
    # lisible par la notation, qui refuse de mélanger avec la version texte
    assert len(load_runs(out, [tasks_fingerprint(), tools_fingerprint()], load_cases())) == 10


def test_pannes_de_notre_cote_puis_reprise(tmp_path):
    alive = FakeAlive(tmp_path / "calls.jsonl", {"task1_1": "reject", "task1_2": "no_tools"})
    out = tmp_path / "T.jsonl"
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--limit", "3") == 1
    errors = lines(tmp_path / "T.errors.jsonl")
    assert [(e["task_id"], e["error_type"]) for e in errors] == [("task1_1", "RunRejected"),
                                                                ("task1_2", "TaskInterrupted")]
    assert [r["task_id"] for r in lines(out)] == ["task1_3"]   # les pannes ne sont pas des résultats
    alive.behaviour = {}
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--limit", "3") == 0
    assert sorted(r["task_id"] for r in lines(out)) == ["task1_1", "task1_2", "task1_3"]


def test_outils_indisponibles_et_fhir_injoignable(tmp_path):
    tid = load_tasks()[0].id
    alive = FakeAlive(tmp_path / "calls.jsonl", {tid: "no_tools"})
    out = tmp_path / "T.jsonl"
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--task", tid) == 1
    assert lines(tmp_path / "T.errors.jsonl")[0]["error"].startswith("aucun appel d'outil")
    alive.behaviour = {tid: "down"}
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--task", tid) == 1
    assert lines(out) == []


def test_refus_avant_tout_run(tmp_path, capsys):
    alive = FakeAlive(tmp_path / "calls.jsonl")
    out = tmp_path / "T.jsonl"
    assert cli(alive, tmp_path, "run", "--config", "F", "--out", str(out), "--limit", "1") == 2   # pas mcp
    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(502, text="bad gateway")))
    capsys.readouterr()
    assert cli(alive, tmp_path, "run", "--config", "T", "--out", str(out), "--limit", "1", mcp_http=down) == 2
    assert "serveur MCP injoignable" in capsys.readouterr().err
    assert alive.bodies == []


def test_connecteurs_un_par_worker(tmp_path):
    alive = FakeAlive(tmp_path / "calls.jsonl")
    assert cli(alive, tmp_path, "connectors", "--config", "T", "--workers", "3") == 0
    assert alive.connectors == [{"name": f"mab-w{w}", "url": f"https://t.trycloudflare.com/{'s' * 24}/mcp?w={w}"}
                                for w in (1, 2, 3)]
