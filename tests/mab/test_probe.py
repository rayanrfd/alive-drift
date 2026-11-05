"""Tests de mab/probe.py : chaque tâche posée après le même préambule. Ni réseau, ni Docker.

Le préambule est fait par la vraie chain.py, sur le faux Alive de tests/fake_room.py ;
on vérifie ensuite l'arbre avec check_tree.
"""

import json

import httpx
import pytest

from alive_drift.client import make_client
from alive_drift.config import Config
from alive_drift.mab.chain import make_chains, run_chains
from alive_drift.mab.check_tree import check_file
from alive_drift.mab.probe import main, read_prefix, tasks_after_prefix
from alive_drift.mab.tasks import first_message, load_funcs, load_tasks, tasks_fingerprint
from fake_room import FakeRoom
from test_check import MODEL

TOKEN = "jeton-de-test"
ROOM = "th-PROBE"
CONFIG = Config(name="sonde", room=ROOM, deployment="dp-PROBE", model=MODEL, reasoning_effort="none")
TASKS = load_tasks()
FUNCS = load_funcs()
FINGERPRINT = tasks_fingerprint()
GET_P = "GET http://localhost:8080/fhir/Patient?identifier=S1"
FINISH_OK = 'FINISH(["S1"])'
LENGTH = 3
PREFIX_TASKS = make_chains(TASKS, LENGTH)[0]


def fhir_ok(url):
    return {"status_code": 200, "data": '{"total": 1}'}


def setup(tmp_path, chains_done=1):
    """Un faux Alive où tout est scripté, le préambule fait par chain.py, configs et .env écrits."""
    room = FakeRoom({t.id: [GET_P, FINISH_OK] for t in TASKS}, room=ROOM)
    prefix = tmp_path / "prefix.jsonl"
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        run_chains(client, CONFIG, make_chains(TASKS, LENGTH), FUNCS, out_path=prefix, fingerprint=FINGERPRINT,
                   length=LENGTH, fhir=fhir_ok, sleep=lambda s: None, limit=chains_done)
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"sonde": {"room": ROOM, "deployment": "dp-PROBE", "model": MODEL,
                                             "reasoning_effort": "none"}}), encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    return room, prefix, configs, env


def probe(room, prefix, configs, env, out, *extra):
    return main(["--config", "sonde", "--configs", str(configs), "--prefix", str(prefix), "--out", str(out),
                 *extra], transport=httpx.MockTransport(room.handler), fhir=fhir_ok,
                server_ok=lambda base: True, sleep=lambda s: None, env_file=env)


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_chaque_tache_posee_sous_la_fin_du_preambule(tmp_path):
    room, prefix, configs, env = setup(tmp_path)
    out = tmp_path / "sonde.jsonl"
    assert probe(room, prefix, configs, env, out, "--limit", "4", "--workers", "2") == 0
    end = lines(prefix)[-1]["runs"][-1]["message_id"]
    recs = lines(out)
    assert len(recs) == 4 and {r["task_id"] for r in recs}.isdisjoint(t.id for t in PREFIX_TASKS)
    for rec in recs:
        assert rec["start_parent"] == end and rec["depth"] == LENGTH and rec["prefix_file"] == "prefix.jsonl"
        assert len(rec["prefix_hash"]) == 12
        task = next(t for t in TASKS if t.id == rec["task_id"])
        assert rec["history"][0]["content"] == first_message(task, FUNCS)      # le message d'une tâche à froid
        assert (first_message(task, FUNCS), end) in room.bodies                 # posé sous la fin du préambule
    # le préambule et les tâches testées, vérifiés ensemble : tout est à sa place, rien de trop
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        report = check_file(client, [prefix, out], sleep=lambda s: None)
    assert report["problems"] == {} and sum(report["strays"].values()) == 0 and report["n_tasks"] == LENGTH + 4


def test_reprise_puis_refus_si_le_preambule_change(tmp_path, capsys):
    room, prefix, configs, env = setup(tmp_path)
    out = tmp_path / "sonde.jsonl"
    assert probe(room, prefix, configs, env, out, "--limit", "2") == 0
    assert probe(room, prefix, configs, env, out, "--limit", "3") == 0 and len(lines(out)) == 3
    recs = lines(out)
    recs[0]["prefix_hash"] = "autre"
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert probe(room, prefix, configs, env, out, "--limit", "3") == 2
    assert "prefix_hash" in capsys.readouterr().err


def test_preambule_incomplet_ou_de_plusieurs_chaines_refuse(tmp_path):
    room, prefix, configs, env = setup(tmp_path)
    rows = lines(prefix)
    prefix.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplet"):
        read_prefix(prefix, CONFIG, FINGERPRINT)
    _, two, _, _ = setup(tmp_path / "deux", chains_done=2)
    with pytest.raises(ValueError, match="chaîne 0 seule"):
        read_prefix(two, CONFIG, FINGERPRINT)
    other = Config(name="autre", room=ROOM, deployment="dp-PROBE", model=MODEL, reasoning_effort="none")
    _, ok, _, _ = setup(tmp_path / "ok")
    with pytest.raises(ValueError, match="config"):
        read_prefix(ok, other, FINGERPRINT)


def test_out_ne_peut_pas_etre_le_preambule(tmp_path, capsys):
    room, prefix, configs, env = setup(tmp_path)
    assert probe(room, prefix, configs, env, prefix) == 2 and "préambule" in capsys.readouterr().err


def test_taches_testees():
    rows = [{"task_id": t.id} for t in PREFIX_TASKS]
    rest = tasks_after_prefix(TASKS, rows)
    assert len(rest) == 300 - LENGTH and not {t.id for t in rest} & {t.id for t in PREFIX_TASKS}
    assert [t.id for t in tasks_after_prefix(TASKS, rows, limit=2)] == [t.id for t in rest[:2]]
    with pytest.raises(ValueError):
        tasks_after_prefix(TASKS, rows, limit=0)
