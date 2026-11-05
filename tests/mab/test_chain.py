"""Tests de mab/chain.py : plusieurs tâches à la suite dans une même conversation. Ni réseau, ni Docker.

Le faux Alive garde les messages de la room comme le vrai (voir test_check_tree.py) :
un run avec un input crée un message « user » sous parent_id, sans les espaces de fin,
puis la réponse « agent » dessous. On vérifie donc aussi les chaînes avec check_tree.
"""

import copy
import json

import httpx
import pytest

from alive_drift.client import make_client
from alive_drift.config import Config
from alive_drift.mab.chain import CHAIN_SEED, load_progress, main, make_chains, run_chains
from alive_drift.mab.check_tree import check_file
from alive_drift.mab.fhir import ServerUnreachable
from alive_drift.mab.tasks import first_message, load_funcs, load_tasks, tasks_fingerprint
from alive_drift.recorder import CampaignStopped
from test_check import MODEL, REAL_RUN

TOKEN = "jeton-de-test"
ROOM = "th-CHAIN"
CONFIG = Config(name="chaine", room=ROOM, deployment="dp-CHAIN", model=MODEL, reasoning_effort="none")
TASKS = load_tasks()
FUNCS = load_funcs()
FINGERPRINT = tasks_fingerprint()
FIRST = {first_message(t, FUNCS): t.id for t in TASKS}
GET_P = "GET http://localhost:8080/fhir/Patient?identifier=S1"
FINISH_OK = 'FINISH(["S1"])'


class FakeRoom:
    """Une room Alive. `replies` : {tâche: réponses successives} ; `bad` : {(tâche, tour): "gemini"}."""

    def __init__(self, replies, bad=None):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.bad = dict(bad or {})
        self.messages, self.bodies, self.place = [], [], {}
        self.n = 0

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
        if body["input"] in FIRST:              # le premier message d'une tâche, où qu'il soit posé
            task, round_no = FIRST[body["input"]], 1
        else:
            task, prev = self.place[body["parent_id"]]
            round_no = prev + 1
        user = self.add("user", body["parent_id"], body["input"].rstrip())
        content = self.replies[task].pop(0)
        agent = self.add("agent", user, content)
        self.place[agent] = (task, round_no)
        run = copy.deepcopy(REAL_RUN)
        run.update(id=agent, parent_id=user, execution_id=f"ex-{self.n}", content=content)
        if self.bad.pop((task, round_no), None) == "gemini":
            run["model"]["served"][0]["model"] = "google/gemini-3.1-flash-lite"
        return httpx.Response(200, json=run)


def fhir_ok(url):
    return {"status_code": 200, "data": '{"total": 1}'}


def chains_of(length, n_tasks=None):
    return make_chains(TASKS if n_tasks is None else TASKS[:n_tasks], length)


def run(tmp_path, room, chains, length, *, workers=1, fhir=fhir_ok, limit=None):
    out = tmp_path / "chaine.jsonl"
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        try:
            result = run_chains(client, CONFIG, chains, FUNCS, out_path=out, fingerprint=FINGERPRINT,
                                length=length, workers=workers, fhir=fhir, sleep=lambda s: None, limit=limit)
        except Exception as err:
            result = err
    return result, out


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def tree(room, out):
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        return check_file(client, out, sleep=lambda s: None)


# --- Les chaînes ------------------------------------------------------------------------

def test_chaines_fixees_par_la_graine():
    chains = make_chains(TASKS, 30)
    assert len(chains) == 10 and all(len(c) == 30 for c in chains)
    assert sorted(t.id for c in chains for t in c) == sorted(t.id for t in TASKS)   # chaque tâche une fois
    assert [t.id for t in make_chains(TASKS, 30)[0]] == [t.id for t in chains[0]]
    assert [t.id for t in make_chains(TASKS, 30, CHAIN_SEED + 1)[0]] != [t.id for t in chains[0]]
    assert len({t.type for t in chains[0]}) >= 5                   # les types sont mélangés
    assert [len(c) for c in make_chains(TASKS, 70)] == [70, 70, 70, 70, 20]
    with pytest.raises(ValueError):
        make_chains(TASKS, 0)


# --- Une chaîne ---------------------------------------------------------------------------

def three_tasks():
    [chain] = chains_of(3, n_tasks=3)
    replies = {chain[0].id: [GET_P, FINISH_OK], chain[1].id: [FINISH_OK], chain[2].id: ["pas une action"]}
    return [chain], replies


def test_une_chaine_les_taches_a_la_suite(tmp_path):
    chains, replies = three_tasks()
    room = FakeRoom(replies)
    result, out = run(tmp_path, room, chains, 3)
    assert result == (3, 0)
    recs = lines(out)
    assert [(r["chain"], r["position"], r["task_id"]) for r in recs] == [(0, i + 1, t.id) for i, t in enumerate(chains[0])]
    # la tâche 2 est posée sous la dernière réponse de la tâche 1, la 3 sous celle de la 2
    assert recs[0]["start_parent"] is None
    assert recs[1]["start_parent"] == recs[0]["runs"][-1]["message_id"] == "mg-a4"
    assert recs[2]["start_parent"] == recs[1]["runs"][-1]["message_id"] == "mg-a6"
    assert room.bodies[2] == (first_message(chains[0][1], FUNCS), "mg-a4")
    # chaque ligne ne garde que les messages de SA tâche, et le message est celui d'une tâche à froid
    for rec, task in zip(recs, chains[0]):
        assert rec["history"][0] == {"role": "user", "content": first_message(task, FUNCS)}
    assert [r["status"] for r in recs] == ["completed", "completed", "agent invalid action"]
    assert all(r["chain_length"] == 3 and r["chain_seed"] == CHAIN_SEED for r in recs)


def test_check_tree_sur_une_chaine(tmp_path):
    chains, replies = three_tasks()
    room = FakeRoom(replies)
    _, out = run(tmp_path, room, chains, 3)
    report = tree(room, out)
    assert report["problems"] == {} and sum(report["strays"].values()) == 0
    # une tâche accrochée ailleurs que sous la fin de la précédente : vu
    next(m for m in room.messages if m["id"] == "mg-u5")["parent_id"] = "mg-a2"
    assert list(tree(room, out)["problems"]) == [chains[0][1].id]


def test_check_tree_start_parent_incoherent(tmp_path):
    chains, replies = three_tasks()
    room = FakeRoom(replies)
    _, out = run(tmp_path, room, chains, 3)
    recs = lines(out)
    recs[2]["start_parent"] = "mg-a2"            # le fichier ne dit plus la même chose qu'Alive
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    problems = tree(room, out)["problems"]
    assert any("start_parent" in p for p in problems[chains[0][2].id])


# --- Interruption et reprise ----------------------------------------------------------------

def test_interruption_puis_reprise_sous_le_meme_message(tmp_path):
    chains, replies = three_tasks()
    second = chains[0][1].id
    replies[second] = [FINISH_OK, FINISH_OK]     # la 1re réponse sera rejetée, la 2e gardée
    room = FakeRoom(replies, bad={(second, 1): "gemini"})
    result, out = run(tmp_path, room, chains, 3)
    assert result == (1, 1) and [r["position"] for r in lines(out)] == [1]
    [err] = lines(tmp_path / "chaine.errors.jsonl")
    assert (err["task_id"], err["chain"], err["position"], err["error_type"]) == (second, 0, 2, "RunRejected")
    # relance : la tâche 2 repart sous la fin de la tâche 1, pas de zéro
    result, out = run(tmp_path, room, chains, 3)
    recs = lines(out)
    assert result == (2, 0) and [r["position"] for r in recs] == [1, 2, 3]
    assert recs[1]["start_parent"] == recs[0]["runs"][-1]["message_id"]
    report = tree(room, out)
    assert report["problems"] == {} and sum(report["strays"].values()) == 2   # le run rejeté reste à côté


def test_serveur_fhir_injoignable_arrete_tout(tmp_path):
    chains, replies = three_tasks()
    result, out = run(tmp_path, FakeRoom(replies), chains, 3,
                      fhir=lambda url: (_ for _ in ()).throw(ServerUnreachable("tombé")))
    assert isinstance(result, ServerUnreachable) and lines(out) == []


def test_erreur_imprevue_arrete_proprement(tmp_path):
    chains, replies = three_tasks()
    result, out = run(tmp_path, FakeRoom(replies), chains, 3, fhir=lambda url: {})
    assert isinstance(result, CampaignStopped) and "erreur imprévue" in str(result) and lines(out) == []


# --- Plusieurs chaînes ----------------------------------------------------------------------

def test_plusieurs_chaines_en_parallele(tmp_path):
    chains = chains_of(2, n_tasks=6)
    room = FakeRoom({t.id: [GET_P, FINISH_OK] for c in chains for t in c})
    result, out = run(tmp_path, room, chains, 2, workers=3)
    assert result == (6, 0)
    recs = lines(out)
    for c in range(3):                          # chaque chaîne reste dans l'ordre, sans se mélanger
        mine = sorted((r for r in recs if r["chain"] == c), key=lambda r: r["position"])
        assert [r["task_id"] for r in mine] == [t.id for t in chains[c]]
        assert mine[1]["start_parent"] == mine[0]["runs"][-1]["message_id"]
    assert tree(room, out)["problems"] == {}


def test_limit_puis_le_reste(tmp_path):
    chains = chains_of(2, n_tasks=6)
    room = FakeRoom({t.id: [FINISH_OK] for c in chains for t in c})
    assert run(tmp_path, room, chains, 2, limit=1)[0] == (2, 0)
    result, out = run(tmp_path, room, chains, 2)
    assert result == (4, 0) and len(lines(out)) == 6


@pytest.mark.parametrize("change, words", [
    (lambda recs: recs[0].update(chain_length=5), "chain_length"),
    (lambda recs: recs.pop(0), "position"),
    (lambda recs: recs[1].update(task_id="task1_1"), "tâche"),
    (lambda recs: recs[1].update(start_parent="mg-x"), "start_parent"),
    (lambda recs: recs[1].update(room_id="th-AUTRE"), "room_id"),
])
def test_reprise_refuse_un_fichier_incoherent(tmp_path, change, words):
    chains, replies = three_tasks()
    _, out = run(tmp_path, FakeRoom(replies), chains, 3)
    recs = lines(out)
    change(recs)
    out.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    with pytest.raises(ValueError, match=words):
        load_progress(out, CONFIG, FINGERPRINT, chains, 3, CHAIN_SEED)


# --- Ligne de commande ----------------------------------------------------------------------

def test_commande_une_chaine(tmp_path, capsys):
    configs = tmp_path / "configs.json"
    configs.write_text(json.dumps({"chaine": {"room": ROOM, "deployment": "dp-CHAIN", "model": MODEL,
                                              "reasoning_effort": "none"}}), encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    chains = make_chains(TASKS, 150)
    room = FakeRoom({t.id: [FINISH_OK] for t in chains[0]})
    out = tmp_path / "out.jsonl"
    code = main(["--config", "chaine", "--configs", str(configs), "--out", str(out), "--chain-length", "150",
                 "--chains", "1"], transport=httpx.MockTransport(room.handler), fhir=fhir_ok,
                server_ok=lambda base: True, sleep=lambda s: None, env_file=env)
    assert code == 0 and len(lines(out)) == 150 and "150 tâches écrites" in capsys.readouterr().out
    assert main(["--config", "chaine", "--configs", str(configs), "--out", str(out), "--chain-length", "0"],
                server_ok=lambda base: True, env_file=env) == 2
