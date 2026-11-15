"""Tests de mab/memory_tools.py : MedAgentBench avec outils MCP et README, sans réseau, ni Alive, ni FHIR.

Le faux Alive tient le dossier de la room (README.md) et joue l'agent : il note le README qu'il
voit, « appelle » un outil FHIR (ligne dans le journal du serveur MCP, avec le worker de son
connecteur), ajoute une ligne au README, puis répond FINISH.
"""

import copy
import json
import threading

import httpx

from alive_drift.config import load_config
from alive_drift.mab.grade import load_cases, load_runs
from alive_drift.mab.memory_tools import MAB_MEMORY_PROMPT, TOOLS, held_out_tasks, life_tasks, main
from alive_drift.mab.tasks import load_funcs, load_tasks, tasks_fingerprint
from alive_drift.mab.tool_loop import now_ms
from alive_drift.mab.tools import call_tool, tool_specs, tools_fingerprint
from alive_drift.memory import EMPTY, MEMORY_RECIPE, README, text_hash
from test_check import REAL_RUN
from test_memory import uploaded

MODEL = REAL_RUN["model"]["requested"]
SPEC = {s.name: s for s in tool_specs(load_funcs())}["Patient_Search"]
TASKS = {t.instruction: t for t in load_tasks()}
ENTRY = {"room": "th-M", "deployment": "dp-M", "model": MODEL, "reasoning_effort": "none",
         "system_prompt": MAB_MEMORY_PROMPT, "tools": TOOLS}


class FakeAlive:
    def __init__(self, log, behaviour=None):
        self.log, self.behaviour = log, behaviour or {}
        self.files, self.seen, self.messages, self.n, self.lock = {}, [], [], 0, threading.Lock()

    def add(self, role, parent, content):
        self.n += 1
        self.messages.append({"id": f"mg-{role[0]}{self.n}", "parent_id": parent, "role": role, "content": content})
        return f"mg-{role[0]}{self.n}"

    def handler(self, request):
        path, q = request.url.path.removeprefix("/api/v1"), request.url.params
        if request.method == "GET" and path == "/threads/th-M":
            return httpx.Response(200, json={"id": "th-M", "workspace_id": "ws-M"})
        if request.method == "GET" and path == "/threads/th-M/messages":
            return httpx.Response(200, json={"data": self.messages, "next_after": None})
        if path.startswith("/workspaces/ws-M/files"):
            if path.endswith("/upload"):
                self.files[q["path"]] = uploaded(request)
                return httpx.Response(200, json={})
            if path.endswith("/download"):
                return httpx.Response(200, content=self.files[q["path"]].encode()) if q["path"] in self.files \
                    else httpx.Response(404, json={"detail": "Not Found"})
            if q.get("path"):
                return httpx.Response(200, json={"data": []})
            return httpx.Response(200, json={"data": [{"name": p, "path": p, "is_dir": False, "size": len(t)}
                                                      for p, t in self.files.items()]})
        body = json.loads(request.content)
        worker = body["connectors"][0].removeprefix("mab-w")
        task = TASKS[body["input"].split("Question: ", 1)[1]]
        what = self.behaviour.get(task.id)
        self.seen.append((task.id, worker, self.files.get(README)))
        content = f'FINISH(["{task.id}"])'
        if what != "no_tools":
            _, record = call_tool(SPEC, {"identifier": task.id}, get=lambda u, b: {"status_code": 200, "data": "{}"})
            with open(self.log, "a") as f:
                f.write(json.dumps({"at": now_ms(), "worker": worker, **record}) + "\n")
        else:
            content = "No tools here."
        self.files[README] = self.files.get(README, "") + f"- {task.id}\n"
        if what == "extra_file":
            self.files["notes.md"] = "x"
        user = self.add("user", None, body["input"])
        agent = self.add("agent", user, content)
        run = copy.deepcopy(REAL_RUN)
        run.update(id=agent, parent_id=user, execution_id=f"ex-{self.n}", content=content)
        run["model"]["served"][0]["calls"] = 4
        if what == "reject":
            self.behaviour.pop(task.id)
            run["model"]["served"][0]["model"] = "google/gemini-3.1-flash-lite"
        return httpx.Response(200, json=run)


def mcp_ok():
    sse = "data: " + json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": [{}] * 9}}) + "\n\n"
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=sse)))


def cli(alive, tmp_path, *argv, entry=ENTRY):
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"M": entry}))
    (tmp_path / "secret.txt").write_text("s" * 24)
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n")
    args = [*argv, "--configs", str(configs)]
    if argv[0] in ("live", "test"):
        args += ["--config", "M", "--tunnel", "https://t", "--secret-file", str(tmp_path / "secret.txt"),
                 "--calls-log", str(alive.log)]
    return main(args, transport=httpx.MockTransport(alive.handler), mcp_http=mcp_ok(),
                server_ok=lambda b: True, env_file=env)


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def test_taches_de_la_vie_et_du_test():
    tasks = load_tasks()
    life, test = life_tasks(tasks), held_out_tasks(tasks)
    assert [t.id for t in life[:11]] == [f"task{k}_1" for k in range(1, 11)] + ["task1_2"]
    assert len(life) == 100 and len(test) == 200 and not {t.id for t in life} & {t.id for t in test}
    assert [t.id for t in held_out_tasks(tasks, per_type=1)] == [f"task{k}_11" for k in range(1, 11)]


def test_vie_puis_test_a_memoire_figee_notable_et_verifiable(tmp_path, capsys):
    alive = FakeAlive(tmp_path / "calls.jsonl")
    vie, mem, vide = tmp_path / "vie.jsonl", tmp_path / "P.jsonl", tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "live", "--worker", "1", "--out", str(vie), "--n", "3") == 0
    rows = lines(vie)
    assert [r["task_id"] for r in rows] == ["task1_1", "task2_1", "task3_1"]
    assert [s[2] for s in alive.seen] == [EMPTY, EMPTY + "- task1_1\n", EMPTY + "- task1_1\n- task2_1\n"]
    assert all(r["calls"][0]["arguments"] == {"identifier": r["task_id"]} for r in rows)   # appels rattachés
    assert rows[1]["readme_before_hash"] == text_hash(rows[0]["readme_after"])
    photo = rows[1]["readme_after"]
    assert cli(alive, tmp_path, "test", "--worker", "4", "--depth", "2", "--live", str(vie),
               "--per-type", "1", "--out", str(mem)) == 0
    assert all(s[1:] == ("4", photo) for s in alive.seen[3:])                              # remis avant CHAQUE tâche
    recs = lines(mem)
    assert len(recs) == 10 and all(r["memory_hash"] == text_hash(photo) and r["memory_depth"] == 2 for r in recs)
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "0", "--per-type", "1", "--out", str(vide)) == 0
    assert all(s[2] == EMPTY for s in alive.seen[13:])
    for path in (vie, mem, vide):        # notables par mab.grade, empreinte de la version outils
        assert load_runs(path, [tasks_fingerprint(), tools_fingerprint()], load_cases())
    capsys.readouterr()
    assert cli(alive, tmp_path, "check", "--runs", str(vie), str(mem), str(vide)) == 0
    assert "23 tâches vérifiées" in capsys.readouterr().out


def test_vie_reprise_apres_un_run_rejete(tmp_path, capsys):
    alive = FakeAlive(tmp_path / "calls.jsonl", {"task2_1": "reject"})
    vie = tmp_path / "vie.jsonl"
    assert cli(alive, tmp_path, "live", "--worker", "1", "--out", str(vie), "--n", "3") == 1
    capsys.readouterr()
    assert cli(alive, tmp_path, "live", "--worker", "1", "--out", str(vie), "--n", "3") == 2
    assert "--restore-readme" in capsys.readouterr().err
    assert cli(alive, tmp_path, "live", "--worker", "1", "--out", str(vie), "--n", "3", "--restore-readme") == 0
    rows = lines(vie)
    assert [r["task_id"] for r in rows] == ["task1_1", "task2_1", "task3_1"]
    assert alive.seen[2] == ("task2_1", "1", rows[0]["readme_after"])


def test_test_continue_apres_une_panne_puis_reprend(tmp_path):
    alive = FakeAlive(tmp_path / "calls.jsonl", {"task2_11": "no_tools"})
    out = tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "0", "--per-type", "1", "--out", str(out)) == 1
    assert len(lines(out)) == 9 and lines(tmp_path / "F.errors.jsonl")[0]["task_id"] == "task2_11"
    alive.behaviour = {}
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "0", "--per-type", "1", "--out", str(out)) == 0
    assert len(lines(out)) == 10


def test_fichier_en_trop_et_refus(tmp_path):
    alive = FakeAlive(tmp_path / "calls.jsonl", {"task1_11": "extra_file"})
    out = tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "0", "--per-type", "1", "--out", str(out)) == 2
    assert len(lines(out)) == 1                                       # la ligne d'abord, puis l'arrêt
    n = len(alive.seen)
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "0", "--per-type", "1", "--out", str(out)) == 2
    assert cli(alive, tmp_path, "live", "--worker", "1", "--out", str(tmp_path / "v.jsonl"), "--n", "2",
               entry={**ENTRY, "system_prompt": "x"}) == 2
    assert cli(alive, tmp_path, "test", "--worker", "2", "--depth", "3", "--per-type", "1",
               "--out", str(tmp_path / "P.jsonl")) == 2                 # pas de --live
    assert len(alive.seen) == n


def test_deploy_recette(tmp_path):
    from test_memory import FakeSetup, setup_cli
    fake = FakeSetup()
    configs = tmp_path / "configs.json"
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n")
    assert main(["deploy", "--name", "MX", "--workspace", "ws-NEW", "--model", MODEL, "--configs", str(configs)],
                transport=httpx.MockTransport(fake.handler), env_file=env) == 0
    config = load_config(configs, "MX")
    assert (config.tools, config.system_prompt) == (TOOLS, MAB_MEMORY_PROMPT)
    assert fake.asked["platform_tools"] == MEMORY_RECIPE["platform_tools"]
    assert ("POST", "/threads", {"workspace_id": "ws-NEW", "title": "memoire"}) in fake.requests
