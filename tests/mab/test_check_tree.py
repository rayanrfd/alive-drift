"""Tests de mab/check_tree.py. Ni réseau, ni Docker.

Un faux Alive garde les messages d'une room comme le vrai (sondes du 23/10) : un run avec
un input crée un message « user » sous parent_id, sans les espaces de fin de l'input
(comme le vrai), puis la réponse « agent » dessous ;
GET /threads/{room}/messages rend {data, next_after}, page par page (?limit, ?after).
Les fichiers vérifiés sont produits par la vraie boucle (loop.run_campaign).
"""

import copy
import json

import httpx
import pytest

from alive_drift.client import make_client
from alive_drift.config import Config
from alive_drift.mab.check_tree import PaginationError, check_file, list_messages, main
from alive_drift.mab.loop import run_campaign
from alive_drift.mab.tasks import first_message, load_funcs, load_tasks, tasks_fingerprint
from test_check import MODEL, REAL_RUN

TOKEN = "jeton-de-test"
ROOM = "th-MAB"
CONFIG = Config(name="mab", room=ROOM, deployment="dp-MAB", model=MODEL, reasoning_effort="none")
TASKS = load_tasks()
FUNCS = load_funcs()
GET_P = "GET http://localhost:8080/fhir/Patient?identifier=S1"
FINISH_OK = 'FINISH(["S1"])'


class FakeRoom:
    """Une room Alive : les runs y écrivent des messages, la liste se lit par pages."""

    def __init__(self, replies, paginate="after"):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.messages = []               # dans l'ordre de création, comme la liste d'Alive
        self.task_of = {}
        self.paginate = paginate         # "after" : comme prévu ; "ignore" : page suivante ignorée
        self.n = 0

    def add(self, role, parent, content):
        self.n += 1
        mid = f"mg-{role[0]}{self.n}"
        self.messages.append({"id": mid, "thread_id": ROOM, "parent_id": parent, "role": role,
                              "content": content, "created_at": 1792769841912 + self.n})
        return mid

    def handler(self, request):
        if request.method == "GET":
            return self.list_page(request)
        body = json.loads(request.content)
        if body["parent_id"] is None:
            task = next(t.id for t in TASKS if body["input"] == first_message(t, FUNCS))
        else:
            task = self.task_of[body["parent_id"]]
        user = self.add("user", body["parent_id"], body["input"].rstrip())
        content = self.replies[task].pop(0)
        agent = self.add("agent", user, content)
        self.task_of[agent] = task
        run = copy.deepcopy(REAL_RUN)
        run.update(id=agent, parent_id=user, execution_id=f"ex-{self.n}", content=content)
        return httpx.Response(200, json=run)

    def list_page(self, request):
        assert request.url.path.endswith(f"/threads/{ROOM}/messages")
        limit = int(request.url.params.get("limit", 1000))
        after = request.url.params.get("after")
        start = 0
        if after is not None and self.paginate == "after":
            start = next(i for i, m in enumerate(self.messages) if m["id"] == after) + 1
        page = self.messages[start:start + limit]
        more = start + limit < len(self.messages)
        return httpx.Response(200, json={"data": page, "next_after": page[-1]["id"] if more else None})


def campaign(tmp_path, room, tasks):
    out = tmp_path / "mab.jsonl"
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        run_campaign(client, CONFIG, tasks, FUNCS, out_path=out, fingerprint=tasks_fingerprint(),
                     fhir=lambda url: {"status_code": 200, "data": '{"total": 1}'}, sleep=lambda s: None)
    return out


def check(room, out, page_size=None):
    with make_client(TOKEN, httpx.MockTransport(room.handler)) as client:
        return check_file(client, out, page_size, sleep=lambda s: None)


T1, T2, T3 = TASKS[0], TASKS[1], TASKS[2]
REPLIES = {T1.id: [GET_P, GET_P, FINISH_OK], T2.id: [FINISH_OK], T3.id: ["réponse invalide"]}
# une tâche 5 : sa consigne finit par "\n", qu'Alive retire du premier message
T5 = next(t for t in TASKS if t.type == "task5")


# --- Une vraie campagne passe -----------------------------------------------------------

@pytest.mark.parametrize("page_size", [None, 1, 2, 7])
def test_campagne_juste(tmp_path, page_size):
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2, T3])
    report = check(room, out, page_size)
    assert report["problems"] == {} and report["n_tasks"] == 3
    assert report["n_messages"] == 10 and sum(report["strays"].values()) == 0


def test_commande_ok(tmp_path, capsys):
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2, T3])
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    code = main(["--runs", str(out), "--page-size", "3"], transport=httpx.MockTransport(room.handler),
                sleep=lambda s: None, env_file=env)
    assert code == 0 and "OK : chaque tâche" in capsys.readouterr().out


# --- Ce que la vérification doit voir ---------------------------------------------------

def broken(tmp_path, change):
    """Une campagne juste, puis un message de la room modifié par change(messages)."""
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2, T3])
    change(room.messages)
    return check(room, out)["problems"]


def by_id(messages, mid):
    return next(m for m in messages if m["id"] == mid)


def test_message_utilisateur_sous_un_autre_parent(tmp_path):
    # le tour 2 de T1 accroché ailleurs : la faille que parent_via_input ne voit pas
    problems = broken(tmp_path, lambda ms: by_id(ms, "mg-u3").update(parent_id="mg-a6"))
    assert list(problems) == [T1.id] and "parent_id 'mg-a6', attendu 'mg-a2'" in problems[T1.id][0]


def test_premier_message_pas_a_la_racine(tmp_path):
    problems = broken(tmp_path, lambda ms: by_id(ms, "mg-u1").update(parent_id="mg-a8"))
    assert "parent_id 'mg-a8', attendu None" in problems[T1.id][0]


def test_contenu_different(tmp_path):
    problems = broken(tmp_path, lambda ms: by_id(ms, "mg-u3").update(content="autre chose"))
    assert "contenu différent" in problems[T1.id][0]


def test_mauvais_role_ou_autre_room(tmp_path):
    problems = broken(tmp_path, lambda ms: (by_id(ms, "mg-a2").update(role="user"),
                                            by_id(ms, "mg-a6").update(thread_id="th-AUTRE")))
    assert any("role 'user'" in p for p in problems[T1.id])
    assert any("thread_id 'th-AUTRE'" in p for p in problems[T1.id])


def test_message_absent(tmp_path):
    problems = broken(tmp_path, lambda ms: ms.remove(by_id(ms, "mg-a8")))
    assert "absent de la room" in problems[T2.id][0]


def test_espaces_de_fin_retires_par_alive_toleres(tmp_path, capsys):
    assert T5.instruction != T5.instruction.rstrip()
    room = FakeRoom({T1.id: [FINISH_OK], T5.id: [FINISH_OK]})
    out = campaign(tmp_path, room, [T1, T5])
    report = check(room, out)
    assert report["problems"] == {} and report["trimmed"] == ["mg-u3"]


def test_autre_difference_que_les_espaces_de_fin_signalee(tmp_path):
    # des espaces retirés au DÉBUT, ou au milieu : pas toléré
    problems = broken(tmp_path / "debut", lambda ms: by_id(ms, "mg-u7").update(content=" " + by_id(ms, "mg-u7")["content"]))
    assert "contenu différent" in problems[T2.id][0]
    problems = broken(tmp_path / "fin", lambda ms: by_id(ms, "mg-u3").update(content=by_id(ms, "mg-u3")["content"][:-1]))
    assert "contenu différent" in problems[T1.id][0]   # un vrai caractère en moins à la fin


# --- Messages hors des chaînes : comptés, pas une erreur --------------------------------

def test_reprise_et_reessai_comptes_a_part(tmp_path):
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2, T3])
    room.add("user", None, "tâche interrompue, reprise ensuite")            # branche abandonnée
    room.add("user", "mg-a2", "message laissé par un réessai")               # sous une chaîne
    report = check(room, out)
    assert report["problems"] == {} and sum(report["strays"].values()) == 2


# --- Refus ------------------------------------------------------------------------------

def test_pagination_non_comprise_refusee(tmp_path):
    room = FakeRoom(REPLIES, paginate="ignore")    # Alive renverrait toujours la 1re page
    out = campaign(tmp_path, room, [T1, T2, T3])
    with pytest.raises(PaginationError, match="revient"):
        check(room, out, page_size=3)


def test_une_seule_room(tmp_path):
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2])
    lines = out.read_text(encoding="utf-8").splitlines()
    other = json.loads(lines[1]) | {"room_id": "th-AUTRE"}
    out.write_text(lines[0] + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="une seule room"):
        check(room, out)


def test_list_messages_reponse_inattendue():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"messages": []}))
    with make_client(TOKEN, transport) as client:
        with pytest.raises(PaginationError, match="data"):
            list_messages(client, ROOM)


def test_commande_refus_et_probleme(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("ALIVE_ACCESS_TOKEN=x\n", encoding="utf-8")
    room = FakeRoom(REPLIES)
    out = campaign(tmp_path, room, [T1, T2, T3])
    by_id(room.messages, "mg-u3")["parent_id"] = "mg-a6"
    code = main(["--runs", str(out)], transport=httpx.MockTransport(room.handler), env_file=env)
    assert code == 1 and "PROBLÈME : 1 tâche(s)" in capsys.readouterr().out
    code = main(["--runs", str(tmp_path / "vide.jsonl")], transport=httpx.MockTransport(room.handler),
                env_file=env)
    assert code == 2 and "aucune tâche" in capsys.readouterr().err
