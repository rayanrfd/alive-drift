"""Un faux Alive qui garde les messages d'une room comme le vrai (sondes du 23/10 et du 03/11).

Partagé par tests/mab/test_chain.py et tests/mab/test_probe.py. Un run avec un input crée
un message « user » sous parent_id (sans les espaces de fin, comme le vrai), puis la
réponse « agent » dessous. GET /threads/{room}/messages rend tous les messages (une page).
L'agent est scripté : `replies` donne, pour chaque tâche, ses réponses successives ; la
tâche d'un run se reconnaît à son premier message, où qu'il soit posé, puis à son parent.
`bad` : {(tâche, tour): "gemini"} pour qu'un run soit rejeté par check_run.
"""

import copy
import json

import httpx

from alive_drift.mab.tasks import first_message, load_funcs, load_tasks
from test_check import REAL_RUN

FIRST = {first_message(t, load_funcs()): t.id for t in load_tasks()}


class FakeRoom:
    def __init__(self, replies, bad=None, room="th-CHAIN"):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.bad = dict(bad or {})
        self.room = room
        self.messages, self.bodies, self.place = [], [], {}
        self.n = 0

    def add(self, role, parent, content):
        self.n += 1
        mid = f"mg-{role[0]}{self.n}"
        self.messages.append({"id": mid, "thread_id": self.room, "parent_id": parent, "role": role,
                              "content": content, "created_at": self.n})
        return mid

    def handler(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": self.messages, "next_after": None})
        body = json.loads(request.content)
        self.bodies.append((body["input"], body["parent_id"]))
        if body["input"] in FIRST:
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
