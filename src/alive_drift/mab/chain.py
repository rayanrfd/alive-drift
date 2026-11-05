"""MedAgentBench en longue conversation : l'agent dérive-t-il de lui-même au fil des tâches ? (morceau 35)

Dans loop.py, chaque tâche est une conversation neuve. Ici, l'agent fait plusieurs tâches
À LA SUITE dans la même conversation, comme un soignant qui traite sa liste de patients
pendant une garde : le premier message de la tâche n°2 est posé sous la dernière réponse
de la tâche n°1, etc. Personne ne change rien à l'agent ; seul l'historique s'accumule.

    U1(tâche a) - A - U - A - ... - A(FINISH a) - U1(tâche b) - A - ... - A(FINISH b) - U1(tâche c) ...
                                               └ start_parent de b         └ start_parent de c

- Le message de chaque tâche est EXACTEMENT celui de loop.py (consigne, fonctions,
  question) : la seule différence avec la tâche faite « à froid » est ce qui la précède.
  On peut donc apparier, tâche par tâche, « à froid » (loop.py) et « en position p »
  (ici), et le test de Richter dit si le comportement a changé avec la conversation.
- Chaînes : les tâches mélangées avec une graine fixe (CHAIN_SEED), puis coupées en
  chaînes de --chain-length tâches. Même graine, même longueur -> mêmes chaînes.
- Chaque tâche finie est écrite tout de suite (une ligne, comme loop.py, plus chain,
  position, start_parent). Reprise : chaque chaîne repart après sa dernière tâche
  écrite, sous son dernier message.
- Une tâche interrompue (run rejeté, erreur d'Alive) arrête SA chaîne (journal d'erreurs) ;
  à la relance, elle est refaite sous le même message, donc l'historique vu par l'agent
  reste celui des tâches écrites. Serveur FHIR injoignable ou erreur imprévue : tout
  s'arrête. Après 5 chaînes interrompues d'affilée, on arrête.
- Coût : à chaque tour, l'agent relit toute la conversation. Le coût d'une chaîne croît
  comme le carré de sa longueur : toujours un essai sur une chaîne d'abord.

    uv run python -m alive_drift.mab.chain --config C54mini --out outputs/mab/C54mini.jsonl --chain-length 10 --chains 1
"""

import argparse
import random
import sys
import threading
from pathlib import Path
from typing import Callable

import httpx

from alive_drift.check import RunRejected
from alive_drift.client import TOKEN_HELP, find_token, is_retryable, make_client, run_with_retries
from alive_drift.config import Config, load_config
from alive_drift.files import alive_detail, append_line, errors_path_for, now_utc, read_records
from alive_drift.mab.fhir import ServerUnreachable, check_server, fhir_get
from alive_drift.mab.loop import MAX_ROUNDS, TaskInterrupted, make_record, play_task
from alive_drift.mab.tasks import (FHIR_API_BASE, FUNCS_PATH, TASKS_PATH, Task, load_funcs,
                                   load_tasks, tasks_fingerprint)
from alive_drift.pool import MAX_WORKERS, run_tasks
from alive_drift.recorder import MAX_CONSECUTIVE_FAILURES, CampaignStopped

CHAIN_SEED = 0          # fixée avant toute campagne ; même graine -> mêmes chaînes


def make_chains(tasks: list[Task], length: int, seed: int = CHAIN_SEED) -> list[list[Task]]:
    """Les tâches mélangées avec `seed`, coupées en chaînes de `length` (la dernière peut
    être plus courte). Lève ValueError si length < 1."""
    if length < 1:
        raise ValueError(f"chain-length doit valoir au moins 1 (reçu {length})")
    order = list(tasks)
    random.Random(seed).shuffle(order)
    return [order[i:i + length] for i in range(0, len(order), length)]


def load_progress(out_path: Path, config: Config, fingerprint: dict, chains: list[list[Task]],
                  length: int, seed: int) -> tuple[dict[int, dict], set[str]]:
    """({chaîne: sa dernière ligne écrite}, execution_id déjà vus).

    Lève ValueError si le fichier n'est pas celui de cette campagne (autre config, room,
    déploiement, modèle, effort, tâches, longueur ou graine des chaînes), si une ligne
    n'est pas à sa place (tâche ou position inattendue, trou dans une chaîne), ou si
    son start_parent n'est pas la fin de la tâche précédente de la chaîne.
    """
    last, executions = {}, set()
    for where, rec in read_records(out_path):
        for field, expected in (("config", config.name), ("room_id", config.room),
                                ("deployment_id", config.deployment), ("model", config.model),
                                ("reasoning_effort", config.reasoning_effort),
                                ("fingerprint", fingerprint), ("chain_length", length),
                                ("chain_seed", seed)):
            if rec.get(field) != expected:
                raise ValueError(f"{where} : {field} {rec.get(field)!r}, attendu {expected!r}")
        c, p = rec.get("chain"), rec.get("position")
        if not (isinstance(c, int) and 0 <= c < len(chains)):
            raise ValueError(f"{where} : chaîne {c!r} inconnue")
        expected_position = last[c]["position"] + 1 if c in last else 1
        if p != expected_position:
            raise ValueError(f"{where} : chaîne {c}, position {p!r}, attendu {expected_position}")
        if rec.get("task_id") != chains[c][p - 1].id:
            raise ValueError(f"{where} : chaîne {c} position {p} : tâche {rec.get('task_id')!r}, "
                             f"attendu {chains[c][p - 1].id!r}")
        expected_parent = last[c]["runs"][-1]["message_id"] if c in last else None
        if rec.get("start_parent") != expected_parent:
            raise ValueError(f"{where} : start_parent {rec.get('start_parent')!r}, attendu {expected_parent!r}")
        ids = {r.get("execution_id") for r in rec.get("runs", [])}
        if ids & executions:
            raise ValueError(f"{where} : execution_id déjà enregistré {sorted(ids & executions)}")
        executions |= ids
        last[c] = rec
    return last, executions


def run_chains(client: httpx.Client, config: Config, chains: list[list[Task]], funcs: list[dict], *,
               out_path, fingerprint: dict, length: int, seed: int = CHAIN_SEED,
               api_base: str = FHIR_API_BASE, max_rounds: int = MAX_ROUNDS, workers: int = 1,
               fhir: Callable[[str], dict] | None = None, sleep=None,
               limit: int | None = None) -> tuple[int, int]:
    """Fait avancer chaque chaîne jusqu'au bout. Renvoie (tâches écrites, chaînes interrompues).

    `chains` : TOUTES les chaînes (pour lire le fichier) ; `limit` : seulement les N premières.

    Lève ValueError sans lancer de run si une option est invalide ou si out_path n'est pas
    le fichier de cette campagne ; ServerUnreachable, CampaignStopped ou l'erreur d'Alive
    qui a arrêté la campagne, une fois les chaînes en cours rangées.
    """
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers doit être entre 1 et {MAX_WORKERS} (reçu {workers})")
    if max_rounds < 1:
        raise ValueError(f"max_rounds doit valoir au moins 1 (reçu {max_rounds})")
    out_path = Path(out_path)
    last, executions = load_progress(out_path, config, fingerprint, chains, length, seed)
    if limit is not None and limit < 1:
        raise ValueError(f"chains doit valoir au moins 1 (reçu {limit})")
    selected = range(len(chains) if limit is None else min(limit, len(chains)))
    todo = [c for c in selected if last.get(c, {}).get("position", 0) < len(chains[c])]
    done_tasks = sum(rec["position"] for rec in last.values())
    if done_tasks:
        print(f"reprise : {done_tasks} tâches déjà dans {out_path}, {len(todo)} chaîne(s) à poursuivre",
              file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path = errors_path_for(out_path)
    fhir = fhir or (lambda url: fhir_get(url, api_base))
    lock = threading.Lock()
    stopping = threading.Event()
    if sleep is None:
        sleep = stopping.wait
    written = [0]

    def send(text: str, parent: str | None) -> dict:
        return run_with_retries(client, config.room, config.deployment, text, config.model,
                                config.reasoning_effort, sleep=sleep, give_up=stopping.is_set,
                                served_model=config.served_model, parent_id=parent,
                                parent_via_input=parent is not None)

    def work(c: int):
        """Une chaîne, de sa première tâche pas encore écrite à la fin. Écrit chaque tâche finie."""
        rec = last.get(c)
        position = rec["position"] + 1 if rec else 1
        parent = rec["runs"][-1]["message_id"] if rec else None
        while position <= len(chains[c]) and not stopping.is_set():
            task = chains[c][position - 1]
            try:
                outcome = play_task(task, funcs, send, fhir, api_base, max_rounds, start_parent=parent)
            except (TaskInterrupted, ServerUnreachable) as err:
                return c, position, err
            except Exception as err:        # un bug ou une réponse imprévue : on arrête proprement
                stop = CampaignStopped(f"erreur imprévue dans {task.id} (chaîne {c}) : {type(err).__name__}: {err}")
                return c, position, TaskInterrupted(0, stop)
            line = make_record(task, outcome, config, api_base, fingerprint, max_rounds)
            line.update(chain=c, position=position, chain_length=length, chain_seed=seed,
                        start_parent=parent)
            ids = {r["execution_id"] for r in outcome["runs"]}
            with lock:
                if ids & executions:
                    return c, position, TaskInterrupted(0, RunRejected(
                        f"execution_id déjà enregistré : {sorted(ids & executions)}"))
                append_line(out_path, line)
                executions.update(ids)
                written[0] += 1
            print(f"chaîne {c} [{position}/{len(chains[c])}] {task.id} : {outcome['status']} "
                  f"en {len(outcome['runs'])} tour(s)", file=sys.stderr)
            parent = outcome["runs"][-1]["message_id"]
            position += 1
        return c, position, None

    state = {"failed": 0, "consecutive": 0, "stop": None}

    def handle(result) -> bool:
        c, position, err = result
        if err is None:
            state["consecutive"] = 0
            return False
        if isinstance(err, ServerUnreachable):
            state["stop"] = state["stop"] or err
            return True
        cause = err.cause
        if not (isinstance(cause, RunRejected) or is_retryable(cause)):
            state["stop"] = state["stop"] or cause
        task = chains[c][position - 1]
        append_line(errors_path, {"task_id": task.id, "chain": c, "position": position,
                                  "config": config.name, "deployment_id": config.deployment,
                                  "round": err.round_no, "error_type": type(cause).__name__,
                                  "error": str(cause), "detail": alive_detail(cause),
                                  "written_at": now_utc()})
        state["failed"] += 1
        state["consecutive"] += 1
        print(f"chaîne {c} arrêtée à la position {position} ({task.id}) : {err}", file=sys.stderr)
        if state["consecutive"] >= MAX_CONSECUTIVE_FAILURES and state["stop"] is None:
            state["stop"] = CampaignStopped(f"{state['consecutive']} chaînes interrompues d'affilée")
        return state["stop"] is not None

    run_tasks(todo, work, handle, workers=workers, stopping=stopping)
    if state["stop"] is not None:
        raise state["stop"]
    return written[0], state["failed"]


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         fhir: Callable[[str], dict] | None = None, server_ok: Callable[[str], bool] | None = None,
         sleep=None, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="MedAgentBench en longue conversation sur Alive.")
    parser.add_argument("--config", required=True, help="config de l'agent dans configs.json")
    parser.add_argument("--configs", default="configs.json")
    parser.add_argument("--out", required=True, help="ex. outputs/mab/C54mini.jsonl")
    parser.add_argument("--chain-length", type=int, required=True, help="tâches par conversation")
    parser.add_argument("--chains", type=int, default=None,
                        help="seulement les N premières chaînes (essai) ; défaut : toutes")
    parser.add_argument("--tasks", default=TASKS_PATH)
    parser.add_argument("--funcs", default=FUNCS_PATH)
    parser.add_argument("--api-base", default=FHIR_API_BASE, help="adresse du serveur FHIR")
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS, help="tours au plus par tâche (défaut 8)")
    parser.add_argument("--workers", type=int, default=1, help="chaînes en même temps (1 à 32)")
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    try:
        config = load_config(args.configs, args.config)
        chains = make_chains(load_tasks(args.tasks), args.chain_length, CHAIN_SEED)
        funcs = load_funcs(args.funcs)
        fingerprint = tasks_fingerprint(args.tasks, args.funcs)
    except (ValueError, OSError) as err:
        print(f"REFUS : {err}", file=sys.stderr)
        return 2
    if not (server_ok or check_server)(args.api_base):
        print(f"REFUS : le serveur FHIR {args.api_base} ne répond pas (Docker lancé ?)", file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            n_ok, n_failed = run_chains(client, config, chains, funcs, out_path=args.out,
                                        fingerprint=fingerprint, length=args.chain_length,
                                        seed=CHAIN_SEED, api_base=args.api_base,
                                        max_rounds=args.max_rounds, workers=args.workers,
                                        fhir=fhir, sleep=sleep, limit=args.chains)
        except (ValueError, OSError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
        except (ServerUnreachable, CampaignStopped, httpx.HTTPStatusError) as err:
            print(f"ARRÊT : {err}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("INTERROMPU : relancer la même commande pour reprendre.", file=sys.stderr)
            return 130
    print(f"{n_ok} tâches écrites, {n_failed} chaîne(s) interrompue(s) à ce lancement -> {args.out}")
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
