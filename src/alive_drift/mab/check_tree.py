"""MedAgentBench : vérifier dans Alive que chaque conversation est celle qu'on a enregistrée (morceau 34).

Pendant la campagne, loop.py vérifie seulement que chaque réponse est sous un message
NEUF (parent_via_input). Ici, une fois la campagne finie, on relit la room entière
(GET /threads/{room}/messages, lecture seule, gratuit) et on vérifie, pour chaque tâche
de <runs>, la chaîne complète :

    U1 (parent null, notre premier message)  <- run 1 : parent_id
     └─ A1 (agent, sa 1re réponse)           <- run 1 : message_id
         └─ U2 (user, notre texte du tour 2) <- run 2 : parent_id
             └─ A2 (agent)                   <- run 2 : message_id ...

Pour chaque message : il existe, il est dans la room, il a le bon rôle, le bon parent,
et le contenu enregistré dans l'historique. C'est ce qui garantit que l'agent a vu
exactement la conversation qu'on note (en conversation « messages », il reçoit la
branche qui mène à son run).

Seule différence tolérée : Alive retire les espaces et retours à la ligne de FIN d'un
input (essai du 23/10 : les consignes des 90 tâches de types 5, 9 et 10 finissent par
un « \n », une espace, ou les deux ; le message stocké a 1 ou 2 caractères de moins). L'agent a donc vu le
premier message sans ces espaces de fin. Ces messages sont comptés à part ; toute autre
différence de contenu est un problème.

En longue conversation (mab/chain.py), le premier message d'une tâche n'est pas à la
racine mais sous la dernière réponse de la tâche précédente (start_parent) : c'est vérifié
aussi.

Les messages de la room qui ne sont dans aucune chaîne sont comptés à part, sans être
une erreur : tâches interrompues puis reprises de zéro (journal d'erreurs), messages
laissés par un réessai d'Alive. Ils ne changent pas ce qu'a vu l'agent.

    uv run python -m alive_drift.mab.check_tree --runs outputs/mab/mab_g54mini.jsonl

Code 0 si toutes les chaînes sont justes, 1 sinon, 2 si refus. Rien n'est écrit.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

from alive_drift.client import RETRY_DELAYS_S, TOKEN_HELP, find_token, is_retryable, make_client
from alive_drift.files import read_records



class PaginationError(RuntimeError):
    """Alive ne pagine pas comme prévu : on refuse plutôt que de vérifier une room incomplète."""


def get_json(client: httpx.Client, path: str, params: dict | None = None, sleep=time.sleep) -> dict:
    """Un GET, réessayé si Alive ou le réseau flanche (429, 5xx), comme message_ids."""
    attempts = len(RETRY_DELAYS_S) + 1
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(path, params=params)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPStatusError, httpx.TransportError) as err:
            if attempt == attempts or not is_retryable(err):
                raise
            sleep(RETRY_DELAYS_S[attempt - 1])
    raise AssertionError("inatteignable")


def list_messages(client: httpx.Client, room: str, page_size: int | None = None, sleep=time.sleep) -> list[dict]:
    """Tous les messages de la room, page par page ({data, next_after}).

    Page suivante : ?after=<next_after> ; page_size : ?limit=, sinon la taille par défaut
    d'Alive. (Sonde du 23/10 : réponse {data, next_after} ; limit=500 refusé, 422.
    Vérifié le 03/11 : limit=10 et after donnent les 44 messages de l'essai en 5 pages.)

    Lève PaginationError si une page redonne un message déjà vu ou si un message n'a pas
    d'id : la page suivante n'a alors pas été comprise, la liste serait fausse.
    """
    messages, seen, after = [], set(), None
    while True:
        params = {} if page_size is None else {"limit": page_size}
        if after is not None:
            params["after"] = after
        body = get_json(client, f"/threads/{room}/messages", params, sleep)
        page = body.get("data")
        if not isinstance(page, list):
            raise PaginationError(f"réponse sans liste « data » : clés {sorted(body)}")
        for message in page:
            mid = message.get("id") if isinstance(message, dict) else None
            if not isinstance(mid, str):
                raise PaginationError(f"message sans id : {message!r:.200}")
            if mid in seen:
                raise PaginationError(f"{mid} revient dans une page suivante (after={after!r}) : "
                                      "Alive n'a pas compris la demande de page suivante")
            seen.add(mid)
            messages.append(message)
        after = body.get("next_after")
        if after is None:
            return messages
        if not page:
            raise PaginationError(f"page vide avec next_after={after!r}")


def check_task(rec: dict, by_id: dict[str, dict], room: str) -> tuple[list[str], set[str], list[str]]:
    """(problèmes, ids des messages de la chaîne, ids des messages aux espaces de fin
    retirés par Alive) pour une tâche de loop.py."""
    problems, chain, trimmed = [], set(), []
    history, runs = rec["history"], rec["runs"]
    roles = [h.get("role") for h in history]
    if len(history) != 2 * len(runs) or roles != ["user", "agent"] * len(runs):
        return [f"historique de {len(history)} messages ({roles[:4]}...) pour {len(runs)} tours"], chain, trimmed

    def expect(mid, role, parent, content, what):
        message = by_id.get(mid)
        if message is None:
            problems.append(f"{what} {mid!r} absent de la room")
            return
        chain.add(mid)
        for field, value in (("thread_id", room), ("role", role), ("parent_id", parent)):
            if message.get(field) != value:
                problems.append(f"{what} {mid} : {field} {message.get(field)!r}, attendu {value!r}")
        actual = message.get("content")
        if actual != content and isinstance(actual, str) and actual == content.rstrip():
            trimmed.append(mid)             # Alive a retiré les espaces de fin : toléré
        elif actual != content:
            problems.append(f"{what} {mid} : contenu différent de l'historique enregistré "
                            f"({len(message.get('content') or '')} caractères contre {len(content)})")

    previous_agent = rec.get("start_parent")     # None, sauf en longue conversation (mab/chain.py)
    for k, run in enumerate(runs, start=1):
        user, agent = run.get("parent_id"), run.get("message_id")
        expect(user, "user", previous_agent, history[2 * k - 2]["content"], f"tour {k}, message utilisateur")
        expect(agent, "agent", user, history[2 * k - 1]["content"], f"tour {k}, réponse de l'agent")
        previous_agent = agent
    return problems, chain, trimmed


def strays(messages: list[dict], chained: set[str]) -> Counter:
    """Les messages hors de toute chaîne, rangés par sorte."""
    ids = {m["id"] for m in messages}
    kinds = Counter()
    for m in messages:
        if m["id"] in chained:
            continue
        if m.get("parent_id") is None:
            kinds["début de conversation hors du fichier (tâche interrompue puis reprise ?)"] += 1
        elif m.get("parent_id") in chained:
            kinds[f"{m.get('role')} branché sur une chaîne enregistrée (réessai ?)"] += 1
        elif m.get("parent_id") in ids:
            kinds[f"{m.get('role')} dans une branche hors du fichier"] += 1
        else:
            kinds[f"{m.get('role')} dont le parent n'est pas dans la room"] += 1
    return kinds


def check_file(client: httpx.Client, runs_path, page_size: int | None = None, sleep=time.sleep) -> dict:
    """Vérifie toutes les tâches de runs_path (un fichier, ou une liste de fichiers de la
    même room : un préambule et les tâches posées après lui). Renvoie {room, n_tasks,
    n_messages, problems, trimmed, strays}.

    Lève ValueError si un fichier est vide ou si les fichiers mélangent plusieurs rooms.
    """
    paths = [runs_path] if isinstance(runs_path, (str, Path)) else list(runs_path)
    records, origin = [], []
    for path in paths:
        found = [rec for _, rec in read_records(Path(path))]
        if not found:
            raise ValueError(f"{path} : aucune tâche (fichier vide ou absent)")
        records += found
        origin += [Path(path).name] * len(found)
    rooms = {rec.get("room_id") for rec in records}
    if len(rooms) != 1 or not isinstance(next(iter(rooms)), str):
        raise ValueError(f"{', '.join(map(str, paths))} : une seule room attendue, trouvé {sorted(map(str, rooms))}")
    room = rooms.pop()
    messages = list_messages(client, room, page_size, sleep)
    by_id = {m["id"]: m for m in messages}
    problems, chained, trimmed = {}, set(), []
    by_place = {(rec["chain"], rec["position"]): rec for rec in records if "chain" in rec}
    for rec, name in zip(records, origin):
        found, chain, cut = check_task(rec, by_id, room)
        if "chain" in rec:                      # longue conversation : à la suite de la tâche d'avant
            before = by_place.get((rec["chain"], rec["position"] - 1))
            expected = before["runs"][-1]["message_id"] if before else None
            if rec["position"] > 1 and before is None:
                found = found + [f"chaîne {rec['chain']} : la tâche en position {rec['position'] - 1} manque"]
            elif rec.get("start_parent") != expected:
                found = found + [f"start_parent {rec.get('start_parent')!r}, attendu {expected!r} "
                                 f"(fin de la tâche précédente de la chaîne)"]
        chained |= chain
        trimmed += cut
        if found:
            problems[rec["task_id"] if len(paths) == 1 else f"{name}:{rec['task_id']}"] = found
    return {"room": room, "n_tasks": len(records), "n_messages": len(messages),
            "problems": problems, "trimmed": trimmed, "strays": strays(messages, chained)}


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         sleep=time.sleep, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="Vérifier dans Alive les conversations d'une campagne MedAgentBench.")
    parser.add_argument("--runs", required=True, nargs="+",
                        help="sortie(s) de mab/loop.py, chain.py ou probe.py d'une même room, "
                             "ex. outputs/mab/P54mini_prefix.jsonl outputs/mab/P54mini.jsonl")
    parser.add_argument("--page-size", type=int, default=None,
                        help="messages par page (défaut : celui d'Alive) ; petit pour tester la pagination")
    args = parser.parse_args(argv)
    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            report = check_file(client, args.runs, args.page_size, sleep)
        except (ValueError, OSError, PaginationError, httpx.HTTPStatusError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
    print(f"room {report['room']} : {report['n_messages']} messages, {report['n_tasks']} tâches vérifiées")
    if report["trimmed"]:
        print(f"  toléré : {len(report['trimmed'])} message(s) dont Alive a retiré les espaces de fin")
    for kind, n in sorted(report["strays"].items()):
        print(f"  hors des chaînes : {n} × {kind}")
    if not report["problems"]:
        print("OK : chaque tâche a la chaîne attendue (parents, rôles, contenus)")
        return 0
    print(f"PROBLÈME : {len(report['problems'])} tâche(s) dont la conversation dans Alive "
          f"n'est pas celle enregistrée")
    for task_id, found in report["problems"].items():
        for problem in found:
            print(f"  {task_id} : {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
