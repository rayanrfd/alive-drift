"""Tests de history.py : préambule HealthBench, questions posées après, vérification. Ni réseau.

Le faux Alive garde les messages d'une room comme le vrai : un run avec un input crée un
message « user » sous parent_id (sans les espaces de fin), puis la réponse « agent » dessous.
"""

import copy
import json

import httpx
import pytest

from alive_drift.client import make_client
from alive_drift.config import Config
from alive_drift.files import load_questions
from alive_drift.history import check_runs, main, read_prefix, run_prefix
from test_check import MODEL, REAL_RUN

ROOM = "th-HIST"
CONFIG = Config(name="H", room=ROOM, deployment="dp-HIST", model=MODEL, reasoning_effort="none")
QUESTIONS = [{"id": str(i), "text": f"question {i} ?" + (" " if i == 3 else "")} for i in range(12)]


class FakeRoom:
    def __init__(self, reject=()):
        self.messages, self.bodies, self.n = [], [], 0
        self.reject = set(reject)           # questions dont le run sera rejeté (modèle servi faux)

    def add(self, role, parent, content):
        self.n += 1
        mid = f"mg-{role[0]}{self.n}"
        self.messages.append({"id": mid, "thread_id": ROOM, "parent_id": parent, "role": role,
                              "content": content, "created_at": self.n})
        return mid

    def handler(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": self.messages, "next_after": None})
        body = json.loads(request.content)
        self.bodies.append((body["input"], body["parent_id"]))
        user = self.add("user", body["parent_id"], body["input"].rstrip())
        agent = self.add("agent", user, f"réponse à « {body['input'].strip()} »")
        run = copy.deepcopy(REAL_RUN)
        run.update(id=agent, parent_id=user, execution_id=f"ex-{self.n}", content=f"réponse à « {body['input'].strip()} »")
        if body["input"] in self.reject:
            self.reject.discard(body["input"])
            run["model"]["served"][0]["model"] = "google/gemini-3.1-flash-lite"
        return httpx.Response(200, json=run)


def files(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text("".join(json.dumps(x) + "\n" for x in QUESTIONS), encoding="utf-8")
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"H": {"room": ROOM, "deployment": "dp-HIST", "model": MODEL,
                                         "reasoning_effort": "none"}}), encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    return q, configs, env


def cli(room, tmp_path, *argv):
    q, configs, env = files(tmp_path)
    args = list(argv)
    if argv[0] != "check":
        args += ["--config", "H", "--configs", str(configs), "--questions", str(q)]
    return main(args, transport=httpx.MockTransport(room.handler), sleep=lambda s: None, env_file=env)


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_prefix_puis_probe_puis_check(tmp_path, capsys):
    room = FakeRoom()
    prefix, out = tmp_path / "prefix.jsonl", tmp_path / "H.jsonl"
    assert cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "4") == 0
    rows = lines(prefix)
    assert [r["question_id"] for r in rows] == ["0", "1", "2", "3"] and [r["position"] for r in rows] == [1, 2, 3, 4]
    assert [r["start_parent"] for r in rows] == [None, "mg-a2", "mg-a4", "mg-a6"]   # chacune sous la précédente
    assert room.bodies[1] == ("question 1 ?", "mg-a2")
    assert cli(room, tmp_path, "probe", "--out", str(out), "--prefix", str(prefix), "--n-tested", "5",
               "--workers", "3") == 0
    recs = lines(out)
    assert sorted(r["question_id"] for r in recs) == ["4", "5", "6", "7", "8"]       # les suivantes, pas le préambule
    end = rows[-1]["message_id"]
    assert all(r["start_parent"] == end and r["depth"] == 4 and r["prefix_file"] == "prefix.jsonl" for r in recs)
    assert all((f"question {r['question_id']} ?", end) in room.bodies for r in recs)
    capsys.readouterr()
    assert cli(room, tmp_path, "check", "--runs", str(prefix), str(out)) == 0
    printed = capsys.readouterr().out
    assert "9 réponses vérifiées" in printed and "toléré : 1 question" in printed and "OK" in printed


def test_check_voit_une_question_mal_placee(tmp_path, capsys):
    room = FakeRoom()
    prefix, out = tmp_path / "prefix.jsonl", tmp_path / "H.jsonl"
    cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "3")
    cli(room, tmp_path, "probe", "--out", str(out), "--prefix", str(prefix), "--n-tested", "2")
    victim = next(m for m in room.messages if m["content"] == "question 4 ?")
    victim["parent_id"] = "mg-a2"                # posée sous une autre réponse du préambule
    capsys.readouterr()
    assert cli(room, tmp_path, "check", "--runs", str(prefix), str(out)) == 1
    assert "question 4 : question posée sous 'mg-a2'" in capsys.readouterr().out


def test_check_question_a_froid(tmp_path):
    # generate (à froid) n'écrit pas start_parent : la question doit être à la racine
    room = FakeRoom()
    out = tmp_path / "F.jsonl"
    from alive_drift.generate import generate
    with make_client("x", httpx.MockTransport(room.handler)) as client:
        generate(client, QUESTIONS[:3], CONFIG, out_path=out, sleep=lambda s: None)
        assert check_runs(client, [out], sleep=lambda s: None)["problems"] == {}
        room.messages[0]["parent_id"] = "mg-a99"
        assert list(check_runs(client, [out], sleep=lambda s: None)["problems"]) == ["0"]


def test_prefix_interrompu_puis_repris(tmp_path):
    room = FakeRoom(reject={"question 2 ?"})
    prefix = tmp_path / "prefix.jsonl"
    assert cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "4") == 1
    assert [r["position"] for r in lines(prefix)] == [1, 2]
    [err] = lines(tmp_path / "prefix.errors.jsonl")
    assert (err["question_id"], err["position"], err["error_type"]) == ("2", 3, "RunRejected")
    assert cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "4") == 0
    rows = lines(prefix)
    assert [r["position"] for r in rows] == [1, 2, 3, 4] and rows[2]["start_parent"] == rows[1]["message_id"]


def test_probe_refuse_un_prefix_incomplet_ou_change(tmp_path, capsys):
    room = FakeRoom(reject={"question 2 ?"})
    prefix, out = tmp_path / "prefix.jsonl", tmp_path / "H.jsonl"
    cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "4")
    capsys.readouterr()
    assert cli(room, tmp_path, "probe", "--out", str(out), "--prefix", str(prefix)) == 2
    assert "incomplet" in capsys.readouterr().err
    cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "4")
    assert cli(room, tmp_path, "probe", "--out", str(out), "--prefix", str(prefix), "--n-tested", "2") == 0
    rows = lines(prefix)
    rows[0]["response"] = rows[0]["response"] + " "          # le préambule a changé depuis
    prefix.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    capsys.readouterr()
    assert cli(room, tmp_path, "probe", "--out", str(out), "--prefix", str(prefix), "--n-tested", "2") == 2
    assert "prefix_hash" in capsys.readouterr().err
    assert cli(room, tmp_path, "probe", "--out", str(prefix), "--prefix", str(prefix)) == 2


def test_read_prefix_refuse_le_desordre(tmp_path):
    room = FakeRoom()
    prefix = tmp_path / "prefix.jsonl"
    cli(room, tmp_path, "prefix", "--out", str(prefix), "--n", "3")
    rows = lines(prefix)
    rows[2]["start_parent"] = rows[0]["message_id"]
    prefix.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="start_parent"):
        read_prefix(prefix, CONFIG, QUESTIONS)


def test_run_prefix_n_invalide(tmp_path):
    with make_client("x", httpx.MockTransport(FakeRoom().handler)) as client:
        with pytest.raises(ValueError):
            run_prefix(client, CONFIG, QUESTIONS, 0, tmp_path / "p.jsonl")
