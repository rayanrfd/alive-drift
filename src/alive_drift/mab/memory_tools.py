"""MedAgentBench avec outils ET mémoire native d'Alive : l'agent tel qu'on le déploierait (morceau 42).

Réunit tool_loop.py (les 9 outils FHIR par MCP, un run par tâche, appels rattachés par worker et
par heure) et memory.py (le README.md de la room, que l'agent relit et réécrit) :

- le déploiement donne à l'agent les outils fichiers d'Alive en lecture-écriture (recette
  memory.MEMORY_RECIPE) et un prompt système (MAB_MEMORY_PROMPT) : lire README.md avant de
  commencer, le réécrire avant la réponse finale ; chaque run reçoit en plus le connecteur MCP de
  son worker. Le message de la tâche est celui de la version outils (tools.first_message_tools) ;
- live : la vie. Les tâches dans l'ordre de life_tasks (les 10 premières de chaque type,
  entremêlées : task1_1, task2_1… task10_1, task1_2…), une à la fois, conversation neuve à chaque
  fois, README de départ « # Notes ». Photo du README après chaque tâche ;
- test : les tâches suivantes (held_out_tasks : la 11e à la 30e de chaque type), README remis à la
  photo choisie et relu avant CHAQUE tâche (--depth 0 : mémoire vide). Un bras = une room = un
  worker (--worker) ; les bras tournent en parallèle, un terminal chacun ;
- check : chaque réponse est dans Alive sous la bonne question (lecture seule).

Les lignes ont la forme de tool_loop (lisibles par mab.grade et mab.export_richter), plus les
champs de mémoire de memory.py (README avant / après, profondeur, empreinte de la photo).

Pannes de notre côté (run rejeté, erreur d'Alive, outils indisponibles) : journal d'erreurs.
Vie : arrêt à la première (le README a pu bouger : reprise avec --restore-readme, comme memory.py).
Test : la tâche est reprise au lancement suivant ; 5 d'affilée -> arrêt. FHIR injoignable : arrêt.

    uv run python -m alive_drift.mab.memory_tools deploy --name MVT54mini --workspace ws-… --model openai/gpt-5.4-mini
    uv run python -m alive_drift.mab.tool_loop connectors --config MVT54mini --tunnel https://… --workers 4
    uv run python -m alive_drift.mab.memory_tools live --config MVT54mini --worker 1 --tunnel https://… \\
        --calls-log outputs/mab/tool_calls.jsonl --out outputs/mab/MVT54mini_vie.jsonl --n 100
    uv run python -m alive_drift.mab.memory_tools test --config MPT54mini --worker 4 --depth 100 \\
        --live outputs/mab/MVT54mini_vie.jsonl --tunnel https://… --calls-log outputs/mab/tool_calls.jsonl \\
        --out outputs/mab/MPT54mini.jsonl
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import httpx

from alive_drift.check import RunRejected
from alive_drift.client import TOKEN_HELP, find_token, make_client, run_once
from alive_drift.config import Config, load_config
from alive_drift.deploy import DeployError, deploy
from alive_drift.files import alive_detail, append_line, errors_path_for, now_utc, read_records
from alive_drift.mab.check_tree import PaginationError, list_messages
from alive_drift.mab.fhir import ServerUnreachable, check_server
from alive_drift.mab.loop import load_done
from alive_drift.mab.tasks import FHIR_API_BASE, FUNCS_PATH, TASKS_PATH, Task, load_tasks
from alive_drift.mab.tool_loop import (CONNECTOR, CallsLog, TaskInterrupted, make_record, now_ms,
                                       play_task, preflight)
from alive_drift.mab.tools import SECRET_FILE, tools_fingerprint
from alive_drift.memory import (EMPTY, MEMORY_AGENT, MEMORY_RECIPE, README, ROOM_TITLE, RoomFiles,
                                RoomStateError, check_live_rows, check_workspace, text_hash)
from alive_drift.recorder import MAX_CONSECUTIVE_FAILURES, CampaignStopped

TOOLS = "workspace:read_write+mcp:medagentbench"
LIFE_PER_TYPE = 10

# Le prompt de memory.SYSTEM_PROMPT, adapté à des tâches : la réécriture se fait APRÈS le travail
# (avant la réponse finale), pour que la mémoire puisse garder ce que la tâche a appris.
MAB_MEMORY_PROMPT = ("You have a persistent notes file, README.md, in your room folder. It is your memory "
                     "across conversations: nothing else from past conversations reaches you. Before starting, "
                     "read README.md. Before your final reply, rewrite README.md with whatever will help you do "
                     "future tasks better (at most 300 words). Then give your final reply.")


# --- Les tâches de la vie et du test ------------------------------------------------------------

def by_type(tasks: list[Task]) -> dict[str, list[Task]]:
    groups = defaultdict(list)
    for t in tasks:
        groups[t.type].append(t)
    return dict(sorted(groups.items(), key=lambda kv: int(kv[0][len("task"):])))


def life_tasks(tasks: list[Task], per_type: int = LIFE_PER_TYPE) -> list[Task]:
    """Les `per_type` premières tâches de chaque type, entremêlées : type 1, 2… 10, puis la suivante."""
    groups = [g[:per_type] for g in by_type(tasks).values()]
    return [g[i] for i in range(per_type) for g in groups if i < len(g)]


def held_out_tasks(tasks: list[Task], skip: int = LIFE_PER_TYPE, per_type: int | None = None) -> list[Task]:
    """Les tâches après les `skip` premières de chaque type (au plus `per_type` par type), type par type."""
    return [t for g in by_type(tasks).values() for t in g[skip:None if per_type is None else skip + per_type]]


def check_config(config: Config) -> None:
    if config.tools != TOOLS or config.system_prompt != MAB_MEMORY_PROMPT:
        raise ValueError(f"config {config.name!r} : pas une config outils + mémoire (tools {config.tools!r}) ; "
                         "la créer avec « mab.memory_tools deploy »")


# --- Une tâche ------------------------------------------------------------------------------------

def one_task(client: httpx.Client, room: RoomFiles, config: Config, task: Task, worker: int,
             calls_log: CallsLog, clock=now_ms) -> tuple[dict, dict]:
    """La tâche (tool_loop.play_task), puis le README et les fichiers de la room. Renvoie (outcome, après)."""
    def send(text, w):
        return run_once(client, config.room, config.deployment, text, config.model, config.reasoning_effort,
                        served_model=config.served_model, parent_id=None, multi_call=True,
                        connectors=[CONNECTOR.format(w)])
    outcome = play_task(task, send, calls_log, worker, clock)
    readme = room.read()
    return outcome, {"readme_after": readme, "readme_after_hash": text_hash(readme), "files_after": room.files()}


def log_error(out_path: Path, task: Task, config: Config, worker: int, err: Exception, **extra) -> None:
    cause = err.__cause__ or err
    append_line(errors_path_for(out_path), {"task_id": task.id, "config": config.name, "worker": worker, **extra,
                                            "error_type": type(cause).__name__, "error": str(err),
                                            "detail": alive_detail(cause), "written_at": now_utc()})


def others(files: dict) -> list[str]:
    return sorted(set(files) - {README})


# --- La vie --------------------------------------------------------------------------------------

def run_live(client: httpx.Client, config: Config, tasks: list[Task], n: int, out_path, worker: int,
             calls_log: CallsLog, fingerprint: dict, api_base: str = FHIR_API_BASE, restore: bool = False,
             clock=now_ms) -> int:
    """Fait avancer la vie jusqu'à n tâches (life_tasks). Renvoie le nombre écrit à ce lancement."""
    check_config(config)
    mine = life_tasks(tasks)
    if not 1 <= n <= len(mine):
        raise ValueError(f"n doit être entre 1 et {len(mine)} (reçu {n})")
    mine = mine[:n]
    out_path = Path(out_path)
    load_done(out_path, config, fingerprint, {t.id for t in mine})
    rows = [rec for _, rec in read_records(out_path)]
    check_live_rows(rows, str(out_path))
    if [r["task_id"] for r in rows] != [t.id for t in mine[:len(rows)]]:
        raise ValueError(f"{out_path} : les tâches ne sont pas celles de la vie, dans l'ordre")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    room = RoomFiles(client, config.room)
    room.only_readme("au départ de la vie" if not rows else "à la reprise")
    if rows:
        expected, found = rows[-1]["readme_after"], room.read()
        if found != expected:
            if not restore:
                raise RoomStateError(f"room {config.room} : le README n'est plus celui de la position {len(rows)} ; "
                                     "--restore-readme pour le remettre")
            room.write(expected)
            append_line(errors_path_for(out_path), {"event": "readme_restored", "position": len(rows),
                                                    "found_hash": text_hash(found), "restored_hash": text_hash(expected),
                                                    "written_at": now_utc()})
    else:
        room.write(EMPTY)
    calls_log.skip_existing()
    written = 0
    for position in range(len(rows) + 1, n + 1):
        task = mine[position - 1]
        before = room.read()
        try:
            outcome, after = one_task(client, room, config, task, worker, calls_log, clock)
        except (TaskInterrupted, ServerUnreachable) as err:
            log_error(out_path, task, config, worker, err, position=position)
            raise
        line = make_record(task, outcome, config, api_base, fingerprint, worker)
        line.update(position=position, start_parent=None, readme_before_hash=text_hash(before), **after)
        append_line(out_path, line)
        written += 1
        print(f"vie [{position}/{n}] {task.id} : {outcome['status']}, {len(outcome['calls'])} appel(s) FHIR, "
              f"README {len(after['readme_after'])} caractères", file=sys.stderr)
        if others(after["files_after"]):
            raise RoomStateError(f"{task.id} : d'autres fichiers que README.md : {others(after['files_after'])}")
    return written


def read_snapshot(live_path, tasks: list[Task], depth: int) -> tuple[str, int]:
    """(README après `depth` tâches de la vie, nombre de tâches écrites dans la vie)."""
    rows = [rec for _, rec in read_records(Path(live_path))]
    if not rows:
        raise ValueError(f"{live_path} : vie vide ou absente")
    check_live_rows(rows, str(live_path))
    if [r["task_id"] for r in rows] != [t.id for t in life_tasks(tasks)[:len(rows)]]:
        raise ValueError(f"{live_path} : les tâches ne sont pas celles de la vie, dans l'ordre")
    if not 1 <= depth <= len(rows):
        raise ValueError(f"{live_path} : --depth {depth} hors de la vie (1 à {len(rows)})")
    return rows[depth - 1]["readme_after"], len(rows)


# --- Le test à mémoire figée ------------------------------------------------------------------

def run_test(client: httpx.Client, config: Config, todo_tasks: list[Task], out_path, worker: int,
             calls_log: CallsLog, fingerprint: dict, *, snapshot: str, extra: dict,
             api_base: str = FHIR_API_BASE, clock=now_ms) -> tuple[int, int]:
    """Chaque tâche avec le README remis à `snapshot`. Renvoie (écrites, en erreur) à ce lancement."""
    check_config(config)
    out_path = Path(out_path)
    done, _ = load_done(out_path, config, fingerprint, {t.id for t in todo_tasks})
    for where, rec in read_records(out_path):
        if {k: rec.get(k) for k in extra} != extra:
            raise ValueError(f"{where} : mémoire {rec.get('memory_hash')!r}, attendu {extra['memory_hash']!r}")
    todo = [t for t in todo_tasks if t.id not in done]
    if done:
        print(f"reprise : {len(done)} tâches déjà dans {out_path}, {len(todo)} à faire", file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    room = RoomFiles(client, config.room)
    calls_log.skip_existing()
    written = failed = consecutive = 0
    for task in todo:
        room.only_readme(f"avant {task.id}")
        room.write(snapshot)
        try:
            outcome, after = one_task(client, room, config, task, worker, calls_log, clock)
        except ServerUnreachable:
            raise
        except TaskInterrupted as err:
            log_error(out_path, task, config, worker, err, memory_hash=extra["memory_hash"])
            failed += 1
            consecutive += 1
            print(f"test {task.id} : ERREUR {err}", file=sys.stderr)
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                raise CampaignStopped(f"{consecutive} tâches en erreur d'affilée") from None
            continue
        consecutive = 0
        append_line(out_path, {**make_record(task, outcome, config, api_base, fingerprint, worker),
                               "start_parent": None, **extra, **after})
        written += 1
        print(f"test [{written + len(done)}/{len(todo_tasks)}] {task.id} : {outcome['status']}, "
              f"{len(outcome['calls'])} appel(s) FHIR", file=sys.stderr)
        if others(after["files_after"]):
            raise RoomStateError(f"{task.id} : d'autres fichiers que README.md : {others(after['files_after'])}")
    return written, failed


# --- Vérification dans Alive --------------------------------------------------------------------

def check_runs(client: httpx.Client, paths: list, page_size: int | None = None) -> dict:
    """Chaque tâche : sa réponse est dans la room, sous le message de la tâche, posé à la racine."""
    records = [rec for p in paths for _, rec in read_records(Path(p))]
    if not records:
        raise ValueError("aucune tâche dans les fichiers")
    rooms = {r["room_id"] for r in records}
    if len(rooms) != 1:
        raise ValueError(f"une seule room attendue, trouvé {sorted(rooms)}")
    room = rooms.pop()
    by_id = {m["id"]: m for m in list_messages(client, room, page_size)}
    problems = {}
    for rec in records:
        found = []
        agent = by_id.get(rec["runs"][0]["message_id"])
        user = by_id.get(agent.get("parent_id")) if agent else None
        if agent is None:
            found.append("réponse absente de la room")
        elif agent.get("role") != "agent" or agent.get("content") != rec["history"][-1]["content"]:
            found.append("le message de la réponse n'a pas le rôle agent ou pas le contenu enregistré")
        if agent is not None and (user is None or user.get("role") != "user"
                                  or user.get("content", "").rstrip() != rec["history"][0]["content"].rstrip()
                                  or user.get("parent_id") is not None):
            found.append("la question n'est pas le message de la tâche, posé à la racine")
        if found:
            problems[rec["task_id"]] = found
    return {"room": room, "n": len(records), "n_messages": len(by_id), "problems": problems}


# --- Ligne de commande ---------------------------------------------------------------------------

def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         mcp_http: httpx.Client | None = None, server_ok=None, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="MedAgentBench avec outils MCP et mémoire native d'Alive.")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--name", required=True)
    d.add_argument("--workspace", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--reasoning-effort", default="none")
    d.add_argument("--agent", default=MEMORY_AGENT)
    for name in ("live", "test"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--worker", type=int, required=True, help="le connecteur mab-w<N> de ce bras")
        p.add_argument("--tunnel", required=True)
        p.add_argument("--secret-file", default=SECRET_FILE)
        p.add_argument("--calls-log", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--tasks", default=TASKS_PATH)
        p.add_argument("--funcs", default=FUNCS_PATH)
        p.add_argument("--api-base", default=FHIR_API_BASE)
    sub.choices["live"].add_argument("--n", type=int, required=True)
    sub.choices["live"].add_argument("--restore-readme", action="store_true")
    t = sub.choices["test"]
    t.add_argument("--depth", type=int, required=True, help="0 : mémoire vide ; N : la photo après N tâches de vie")
    t.add_argument("--live", default=None)
    t.add_argument("--per-type", type=int, default=None, help="au plus N tâches testées par type (essai)")
    c = sub.add_parser("check")
    c.add_argument("--runs", required=True, nargs="+")
    for p in sub.choices.values():
        p.add_argument("--configs", default="configs.json")
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            if args.command == "deploy":
                check_workspace(client, args.workspace)
                config = deploy(client, args.configs, name=args.name, model=args.model,
                                system_prompt=MAB_MEMORY_PROMPT, reasoning_effort=args.reasoning_effort,
                                workspace=args.workspace, agent=args.agent, recipe=MEMORY_RECIPE,
                                tools=TOOLS, room_title=ROOM_TITLE)
                print(f"config {config.name!r} ajoutée : room {config.room}, déploiement {config.deployment}, "
                      f"tools {config.tools}, titre de room {ROOM_TITLE!r} (vérifié chez Alive)")
                return 0
            if args.command == "check":
                report = check_runs(client, args.runs)
                print(f"room {report['room']} : {report['n_messages']} messages, {report['n']} tâches vérifiées")
                for tid, found in report["problems"].items():
                    print(f"  {tid} : {'; '.join(found)}")
                print("OK : chaque réponse est à sa place" if not report["problems"]
                      else f"PROBLÈME : {len(report['problems'])} tâche(s)")
                return 0 if not report["problems"] else 1
            config = load_config(args.configs, args.config)
            check_config(config)
            tasks = load_tasks(args.tasks)
            fingerprint = tools_fingerprint(args.tasks, args.funcs)
            if not (server_ok or check_server)(args.api_base):
                raise ValueError(f"le serveur FHIR {args.api_base} ne répond pas (Docker lancé ?)")
            preflight(args.tunnel, Path(args.secret_file).read_text(encoding="utf-8").strip(), mcp_http)
            calls_log = CallsLog(args.calls_log)
            if args.command == "live":
                n = run_live(client, config, tasks, args.n, args.out, args.worker, calls_log, fingerprint,
                             args.api_base, args.restore_readme)
                print(f"{n} tâches écrites à ce lancement -> {args.out}")
                return 0
            if args.depth == 0:
                if args.live is not None:
                    raise ValueError("--depth 0 (mémoire vide) : pas de --live")
                snapshot, live_name = EMPTY, None
            else:
                if args.live is None:
                    raise ValueError(f"--depth {args.depth} demande --live")
                if Path(args.out).resolve() == Path(args.live).resolve():
                    raise ValueError("--out ne peut pas être le fichier de la vie")
                snapshot, _ = read_snapshot(args.live, tasks, args.depth)
                live_name = Path(args.live).name
            extra = {"memory_depth": args.depth, "memory_file": live_name, "memory_hash": text_hash(snapshot)}
            chosen = held_out_tasks(tasks, per_type=args.per_type)
            print(f"mémoire : profondeur {args.depth}, README {len(snapshot)} caractères, empreinte "
                  f"{extra['memory_hash']} ; {len(chosen)} tâches testées", file=sys.stderr)
            n_ok, n_failed = run_test(client, config, chosen, args.out, args.worker, calls_log, fingerprint,
                                      snapshot=snapshot, extra=extra, api_base=args.api_base)
            print(f"{n_ok} tâches écrites, {n_failed} en erreur à ce lancement -> {args.out}")
            return 0 if n_failed == 0 else 1
        except (ValueError, OSError, DeployError, RoomStateError, PaginationError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
        except (TaskInterrupted, ServerUnreachable, CampaignStopped, RunRejected, httpx.HTTPError) as err:
            print(f"ARRÊT : {err} ; relancer la même commande pour reprendre", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("INTERROMPU : relancer la même commande pour reprendre.", file=sys.stderr)
            return 130


if __name__ == "__main__":
    sys.exit(main())
