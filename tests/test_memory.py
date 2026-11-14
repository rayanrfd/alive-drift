"""Tests de memory.py : phase de vie, test à mémoire figée, état de la room. Ni réseau.

Le faux Alive imite ce que l'essai du 14/11 a montré : le dossier de la room (lister, déposer,
relire README.md) et des runs avec outils (3 appels au modèle) où l'agent lit le README puis
le réécrit (ici : il y ajoute une ligne avec la question), dans une conversation neuve.
"""

import copy
import json

import httpx

from alive_drift.config import load_config
from alive_drift.memory import EMPTY, MEMORY_RECIPE, README, ROOM_TITLE, SYSTEM_PROMPT, TOOLS, main, text_hash
from test_check import MODEL, REAL_RUN

ROOM, WS = "th-MEM", "ws-MEM"
QUESTIONS = [{"id": str(i), "text": f"question {i} ?"} for i in range(10)]
ENTRY = {"room": ROOM, "deployment": "dp-MEM", "model": MODEL, "reasoning_effort": "none",
         "system_prompt": SYSTEM_PROMPT, "tools": TOOLS}


def uploaded(request) -> str:
    """Le contenu du fichier d'un upload multipart (un seul fichier)."""
    part = request.read().split(b"\r\n\r\n", 1)[1]
    return part.rsplit(b"\r\n--", 1)[0].decode("utf-8")


class FakeAlive:
    def __init__(self, reject=(), extra_file_at=None, broken_upload=False):
        self.files = {}            # le dossier de la room : chemin -> texte
        self.seen = []             # (question, README au moment du run)
        self.messages, self.n = [], 0
        self.reject, self.extra_file_at, self.broken_upload = set(reject), extra_file_at, broken_upload

    def add(self, role, parent, content):
        self.n += 1
        mid = f"mg-{role[0]}{self.n}"
        self.messages.append({"id": mid, "thread_id": ROOM, "parent_id": parent, "role": role,
                              "content": content, "created_at": self.n})
        return mid

    def handler(self, request):
        path, q = request.url.path.removeprefix("/api/v1"), request.url.params
        if request.method == "GET" and path == f"/threads/{ROOM}":
            return httpx.Response(200, json={"id": ROOM, "workspace_id": WS})
        if request.method == "GET" and path == f"/threads/{ROOM}/messages":
            return httpx.Response(200, json={"data": self.messages, "next_after": None})
        if path.startswith(f"/workspaces/{WS}/files"):
            assert q["thread_id"] == ROOM
            if path.endswith("/upload"):
                if not self.broken_upload:
                    self.files[q["path"]] = uploaded(request)
                return httpx.Response(200, json={"path": q["path"]})
            if path.endswith("/download"):
                if q["path"] not in self.files:
                    return httpx.Response(404, json={"detail": "Not Found"})
                return httpx.Response(200, content=self.files[q["path"]].encode("utf-8"))
            if q.get("path", "") == ".alive":
                return httpx.Response(200, json={"data": []})
            data = [{"name": ".alive", "path": ".alive", "is_dir": True, "size": 0}]
            data += [{"name": p, "path": p, "is_dir": False, "size": len(t)} for p, t in self.files.items()]
            return httpx.Response(200, json={"data": data})
        if request.method == "POST" and path == f"/threads/{ROOM}/deployments/dp-MEM/runs":
            body = json.loads(request.content)
            assert body["parent_id"] is None                     # toujours une conversation neuve
            readme = self.files.get(README)
            self.seen.append((body["input"], readme))
            self.files[README] = (readme or "") + f"- {body['input']}\n"   # l'agent réécrit son buffer
            if body["input"] == self.extra_file_at:
                self.files["notes.md"] = "x"
            user = self.add("user", None, body["input"])
            agent = self.add("agent", user, f"réponse à {body['input']}")
            run = copy.deepcopy(REAL_RUN)
            run.update(id=agent, parent_id=user, execution_id=f"ex-{self.n}", content=f"réponse à {body['input']}")
            run["model"]["served"][0]["calls"] = 3
            if body["input"] in self.reject:
                self.reject.discard(body["input"])
                run["model"]["served"][0]["model"] = "google/gemini-3.1-flash-lite"
            return httpx.Response(200, json=run)
        return httpx.Response(404, json={"detail": f"inattendu : {request.method} {path}"})


def cli(alive, tmp_path, *argv, entry=ENTRY):
    q = tmp_path / "q.jsonl"
    q.write_text("".join(json.dumps(x) + "\n" for x in QUESTIONS), encoding="utf-8")
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"M": entry}), encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    args = list(argv)
    if argv[0] in ("live", "test"):
        args += ["--config", "M", "--configs", str(configs), "--questions", str(q)]
    return main(args, transport=httpx.MockTransport(alive.handler), sleep=lambda s: None, env_file=env)


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_vie_puis_test_a_memoire_figee_puis_check(tmp_path, capsys):
    alive = FakeAlive()
    vie, mem, vide = tmp_path / "vie.jsonl", tmp_path / "P.jsonl", tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3") == 0
    rows = lines(vie)
    assert [r["position"] for r in rows] == [1, 2, 3] and all(r["calls"] == 3 for r in rows)
    # la mémoire passe d'une question à l'autre, et seulement elle
    assert alive.seen == [("question 0 ?", EMPTY), ("question 1 ?", EMPTY + "- question 0 ?\n"),
                          ("question 2 ?", EMPTY + "- question 0 ?\n- question 1 ?\n")]
    assert rows[2]["readme_after"] == EMPTY + "- question 0 ?\n- question 1 ?\n- question 2 ?\n"
    assert rows[1]["readme_before_hash"] == rows[0]["readme_after_hash"]

    assert cli(alive, tmp_path, "test", "--out", str(mem), "--live", str(vie), "--depth", "2",
               "--from", "3", "--n-tested", "3") == 0
    photo = rows[1]["readme_after"]
    assert alive.seen[3:] == [(f"question {i} ?", photo) for i in (3, 4, 5)]   # remis avant CHAQUE question
    recs = lines(mem)
    assert all((r["memory_depth"], r["memory_file"], r["memory_hash"]) == (2, "vie.jsonl", text_hash(photo))
               for r in recs)
    assert recs[0]["readme_after"] == photo + "- question 3 ?\n"               # ce que l'agent a écrit, gardé

    assert cli(alive, tmp_path, "test", "--out", str(vide), "--depth", "0", "--from", "3", "--n-tested", "2") == 0
    assert alive.seen[6:] == [("question 3 ?", EMPTY), ("question 4 ?", EMPTY)]
    assert lines(vide)[0]["memory_file"] is None
    capsys.readouterr()
    assert cli(alive, tmp_path, "check", "--runs", str(vie), str(mem), str(vide)) == 0
    assert "8 réponses vérifiées" in capsys.readouterr().out


def test_test_reprend_sans_refaire(tmp_path):
    alive = FakeAlive(reject={"question 4 ?"})
    out = tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "test", "--out", str(out), "--depth", "0", "--from", "3", "--n-tested", "3") == 1
    assert [r["question_id"] for r in lines(out)] == ["3"]
    assert cli(alive, tmp_path, "test", "--out", str(out), "--depth", "0", "--from", "3", "--n-tested", "3") == 0
    assert [r["question_id"] for r in lines(out)] == ["3", "4", "5"]
    assert all(readme == EMPTY for _, readme in alive.seen)
    # même fichier, autre mémoire : refusé
    vie = tmp_path / "vie.jsonl"
    cli(alive, tmp_path, "live", "--out", str(vie), "--n", "2")
    assert cli(alive, tmp_path, "test", "--out", str(out), "--live", str(vie), "--depth", "1",
               "--from", "3", "--n-tested", "3") == 2


def test_vie_reprise_apres_un_run_rejete(tmp_path, capsys):
    alive = FakeAlive(reject={"question 1 ?"})
    vie = tmp_path / "vie.jsonl"
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3") == 1
    assert [r["position"] for r in lines(vie)] == [1]
    # le run rejeté a quand même réécrit le README : la reprise refuse...
    capsys.readouterr()
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3") == 2
    assert "--restore-readme" in capsys.readouterr().err
    # ... sauf si on demande explicitement de remettre le README de la dernière ligne
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3", "--restore-readme") == 0
    rows = lines(vie)
    assert [r["question_id"] for r in rows] == ["0", "1", "2"]
    assert alive.seen[2] == ("question 1 ?", rows[0]["readme_after"])
    events = [e.get("event", e.get("error_type")) for e in lines(tmp_path / "vie.errors.jsonl")]
    assert events == ["RunRejected", "readme_restored"]


def test_readme_non_remis_aucun_run(tmp_path, capsys):
    alive = FakeAlive(broken_upload=True)
    alive.files[README] = "autre chose\n"
    out = tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "test", "--out", str(out), "--depth", "0", "--from", "3", "--n-tested", "2") == 2
    assert "relu différent" in capsys.readouterr().err and alive.seen == [] and not out.exists()


def test_fichier_en_trop_arrete(tmp_path, capsys):
    alive = FakeAlive(extra_file_at="question 4 ?")
    out = tmp_path / "F.jsonl"
    assert cli(alive, tmp_path, "test", "--out", str(out), "--depth", "0", "--from", "3", "--n-tested", "3") == 2
    assert [r["question_id"] for r in lines(out)] == ["3", "4"]                # la ligne est écrite d'abord
    assert lines(out)[1]["files_after"] == {README: len(EMPTY + "- question 4 ?\n"), "notes.md": 1}
    capsys.readouterr()
    assert cli(alive, tmp_path, "test", "--out", str(out), "--depth", "0", "--from", "3", "--n-tested", "3") == 2
    assert "notes.md" in capsys.readouterr().err and len(alive.seen) == 2     # aucun run de plus


def test_refus_avant_tout_run(tmp_path):
    alive = FakeAlive()
    vie = tmp_path / "vie.jsonl"
    out = tmp_path / "P.jsonl"
    sans_outils = {k: v for k, v in ENTRY.items() if k != "tools"}
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3", entry=sans_outils) == 2
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3", entry={**ENTRY, "system_prompt": "x"}) == 2
    assert alive.seen == []
    cli(alive, tmp_path, "live", "--out", str(vie), "--n", "3")
    n = len(alive.seen)
    for argv in (["--depth", "2", "--from", "3"],                         # pas de --live
                 ["--depth", "2", "--live", str(vie), "--from", "1"],     # questions de la vie testées
                 ["--depth", "5", "--live", str(vie), "--from", "3"],     # plus profond que la vie
                 ["--depth", "0", "--live", str(vie), "--from", "3"],     # mémoire vide avec --live
                 ["--depth", "2", "--live", str(vie), "--from", "8"]):    # au-delà du fichier
        assert cli(alive, tmp_path, "test", "--out", str(out), "--n-tested", "3", *argv) == 2, argv
    assert cli(alive, tmp_path, "test", "--out", str(vie), "--depth", "2", "--live", str(vie),
               "--from", "3", "--n-tested", "3") == 2
    assert len(alive.seen) == n


def test_vie_continue_avec_un_n_plus_grand(tmp_path, capsys):
    # essai sur 2 questions, puis la vie complète : la même chaîne de README
    alive = FakeAlive()
    vie = tmp_path / "vie.jsonl"
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "2") == 0
    assert cli(alive, tmp_path, "live", "--out", str(vie), "--n", "4") == 0
    rows = lines(vie)
    assert [r["position"] for r in rows] == [1, 2, 3, 4]
    assert alive.seen[2] == ("question 2 ?", rows[1]["readme_after"])
    # une photo plus profonde que la vie écrite : refusée
    capsys.readouterr()
    assert cli(alive, tmp_path, "test", "--out", str(tmp_path / "P.jsonl"), "--depth", "5", "--live", str(vie),
               "--from", "4", "--n-tested", "2") == 2
    assert "hors de la phase de vie" in capsys.readouterr().err


# --- workspace et deploy ---------------------------------------------------------------------

class FakeSetup:
    """POST/GET /workspaces, puis les trois appels de deploy (réglages renvoyés tels que demandés)."""

    def __init__(self, tamper=None):
        self.tamper, self.asked, self.requests = tamper, {}, []
        self.ws = {"id": "ws-NEW", "name": "x", "status": "active", "thread_management_enabled": False,
                   "reflection_learnings_enabled": False, "reflection_tool_improvements_enabled": False,
                   "reflection_journal_updates_enabled": False}

    def handler(self, request):
        path = request.url.path.removeprefix("/api/v1")
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, path, body))
        if request.method == "POST" and path == "/workspaces":
            return httpx.Response(200, json={"id": "ws-NEW"})
        if request.method == "GET" and path == "/workspaces":
            ws = dict(self.ws)
            if self.tamper:
                self.tamper(ws)
            return httpx.Response(200, json={"data": [{"id": "ws-other"}, ws]})
        if request.method == "POST" and path == "/threads":
            return httpx.Response(200, json={"id": "th-NEW"})
        if request.method == "POST" and path == "/threads/th-NEW/deployments":
            self.asked.update(body)
            return httpx.Response(200, json={"id": "dp-NEW"})
        if request.method == "PATCH":
            a = self.asked
            return httpx.Response(200, json={
                "id": "dp-NEW", "thread_id": "th-NEW", "agent_id": a["agent_id"], "status": "active",
                "model": a["model"], "reasoning_effort": body["reasoning_effort"],
                "run_defaults": {"context": a["context"], "conversation": a["conversation"],
                                 "model_fallback": a["model_fallback"], "platform_tools": a["platform_tools"],
                                 "system_prompt": a["system_prompt"]}})
        return httpx.Response(404, json={"detail": "inattendu"})


def setup_cli(fake, tmp_path, *argv):
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    return main(list(argv), transport=httpx.MockTransport(fake.handler), env_file=env)


def test_workspace_cree_et_verifie(tmp_path, capsys):
    fake = FakeSetup()
    assert setup_cli(fake, tmp_path, "workspace", "--name", "drift-memoire") == 0
    assert "ws-NEW" in capsys.readouterr().out
    assert fake.requests[0] == ("POST", "/workspaces", {"name": "drift-memoire", **{k: False for k in fake.ws if k.endswith("enabled")}})
    fake = FakeSetup(tamper=lambda ws: ws.update(reflection_learnings_enabled=True))
    assert setup_cli(fake, tmp_path, "workspace", "--name", "drift-memoire") == 2
    assert "reflection_learnings_enabled" in capsys.readouterr().err


def test_deploy_recette_memoire(tmp_path):
    fake = FakeSetup()
    configs = tmp_path / "configs.json"
    assert setup_cli(fake, tmp_path, "deploy", "--name", "MX", "--workspace", "ws-NEW", "--model", MODEL,
                     "--configs", str(configs)) == 0
    assert ("POST", "/threads", {"workspace_id": "ws-NEW", "title": ROOM_TITLE}) in fake.requests
    assert fake.asked["platform_tools"] == MEMORY_RECIPE["platform_tools"]
    assert fake.asked["context"] == {"room": True, "aliveness": False, "notice": False}
    config = load_config(configs, "MX")
    assert (config.tools, config.system_prompt, config.room) == (TOOLS, SYSTEM_PROMPT, "th-NEW")
    # un workspace dont un moteur tourne : refusé avant de créer quoi que ce soit
    fake = FakeSetup(tamper=lambda ws: ws.update(thread_management_enabled=True))
    assert setup_cli(fake, tmp_path, "deploy", "--name", "MY", "--workspace", "ws-NEW", "--model", MODEL,
                     "--configs", str(configs)) == 2
    assert [m for m, _, _ in fake.requests] == ["GET"]
