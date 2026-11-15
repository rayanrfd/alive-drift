"""MedAgentBench avec de vrais outils sur Alive : une tâche = UN run, l'agent appelle les outils lui-même (morceau 41).

Différence avec loop.py (version texte) : ce n'est plus nous qui lisons « GET … » dans la
réponse et renvoyons le résultat tour par tour. L'agent reçoit le message de la tâche
(tools.first_message_tools), Alive lui donne les 9 outils FHIR de notre serveur MCP
(tool_server.py, derrière un tunnel) et fait la boucle d'outils lui-même ; le run se termine
sur sa réponse finale, qui doit être FINISH([...]).

Rattacher les appels à la tâche : Alive n'envoie aucun identifiant de run au serveur (sonde du
15/11). Chaque worker a donc SON connecteur (mab-w1, mab-w2… : la même adresse avec ?w=1,
?w=2…) et ne fait qu'une tâche à la fois ; les appels d'une tâche sont ceux de son worker entre
le départ et la fin de son run (même horloge : le serveur et ce programme tournent sur le Mac).

    connectors : déclare les connecteurs mab-w1…mab-wN dans le workspace de la config (gratuit).
                 Alive garde la liste des outils depuis cette déclaration : ne plus y toucher
                 pendant une campagne (sonde 2 : un run lancé pendant un changement d'adresse
                 n'a pas vu l'outil) ;
    deploy     : une room et un déploiement (recette de mesure, aucun outil Alive), config
                 avec tools = « mcp:medagentbench » (gratuit) ;
    run        : les tâches. Avant tout run, vérifie le serveur FHIR et le serveur MCP à travers
                 le tunnel (9 outils). Une ligne par tâche, lisible par mab.grade et
                 mab.export_richter comme celles de loop.py (historique reconstitué).

Statuts : FINISH -> « completed » ; une autre réponse finale -> « agent invalid action ».
Comptés comme une panne de NOTRE côté (journal d'erreurs, tâche reprise au lancement suivant,
5 d'affilée -> arrêt) : run rejeté ou erreur d'Alive (un seul essai par tâche, sans réessai : les
appels d'un run raté se mêleraient à ceux du suivant) ; aucun appel d'outil ET pas de FINISH (les
outils n'étaient sans doute pas disponibles). Serveur FHIR injoignable : arrêt.

    uv run python -m alive_drift.mab.tool_loop connectors --config T54mini --tunnel https://….trycloudflare.com --workers 4
    uv run python -m alive_drift.mab.tool_loop run --config T54mini --tunnel https://….trycloudflare.com \\
        --calls-log outputs/mab/tool_calls.jsonl --out outputs/mab/T54mini.jsonl --per-type 1 --workers 4
"""

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from alive_drift.check import RunRejected
from alive_drift.client import TOKEN_HELP, find_token, is_retryable, make_client, run_once
from alive_drift.config import Config, load_config
from alive_drift.deploy import DeployError, deploy
from alive_drift.files import alive_detail, append_line, errors_path_for, now_utc, read_records
from alive_drift.mab.actions import FINISH, parse_reply
from alive_drift.mab.fhir import ServerUnreachable, check_server
from alive_drift.mab.loop import COMPLETED, INVALID_ACTION, load_done, run_summary, select_tasks
from alive_drift.mab.tasks import FHIR_API_BASE, FUNCS_PATH, TASKS_PATH, Task, load_tasks
from alive_drift.mab.tools import SECRET_FILE, first_message_tools, history_from_calls, tools_fingerprint
from alive_drift.memory import check_workspace
from alive_drift.pool import MAX_WORKERS, run_tasks
from alive_drift.recorder import MAX_CONSECUTIVE_FAILURES, CampaignStopped

TOOLS = "mcp:medagentbench"
CONNECTOR = "mab-w{}"
N_TOOLS = 9
SETTLE_S = 15  # après la déclaration des connecteurs (sonde 3)


class TaskInterrupted(Exception):
    """La tâche n'a pas pu aller au bout à cause de notre installation ou d'Alive."""


def now_ms() -> str:
    """Même format que l'heure du serveur MCP (tool_server.now_ms) : comparable comme du texte."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def mcp_url(tunnel: str, secret: str, worker: int | None = None) -> str:
    base = f"{tunnel.rstrip('/')}/{secret}/mcp"
    return base if worker is None else f"{base}?w={worker}"


# --- Les appels enregistrés par le serveur ----------------------------------------------------

class CallsLog:
    """Le journal du serveur MCP, relu au fur et à mesure (seulement les lignes nouvelles)."""

    def __init__(self, path):
        self.path, self.offset, self.lines, self.lock = Path(path), 0, [], threading.Lock()

    def _read_new(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        complete = chunk[:chunk.rfind(b"\n") + 1]   # une ligne en cours d'écriture attend le tour suivant
        self.offset += len(complete)
        self.lines += [json.loads(l) for l in complete.decode("utf-8").splitlines() if l.strip()]

    def skip_existing(self) -> None:
        """Ignore ce qui est déjà dans le journal (lancements précédents)."""
        with self.lock:
            self._read_new()
            self.lines = []

    def calls(self, worker: int, start: str, end: str) -> list[dict]:
        """Les appels du worker entre start et end, dans l'ordre du journal."""
        with self.lock:
            self._read_new()
            return [c for c in self.lines if c.get("worker") == str(worker) and start <= c["at"] <= end]


# --- Une tâche ------------------------------------------------------------------------------

def play_task(task: Task, send, calls_log: CallsLog, worker: int, clock=now_ms) -> dict:
    """Un run pour la tâche, puis ses appels d'outils. Renvoie {status, result, history, runs, calls}."""
    text = first_message_tools(task)
    start = clock()
    try:
        run = send(text, worker)
    except (RunRejected, httpx.HTTPStatusError, httpx.TransportError) as err:
        raise TaskInterrupted(f"{type(err).__name__} : {err}") from err
    end = clock()
    calls = calls_log.calls(worker, start, end)
    if any(c.get("unreachable") for c in calls):
        raise ServerUnreachable(f"{task.id} : le serveur FHIR n'a pas répondu pendant la tâche")
    action = parse_reply(run["content"])
    if not calls and action.kind != FINISH:
        raise TaskInterrupted("aucun appel d'outil et pas de FINISH : outils sans doute indisponibles")
    status = COMPLETED if action.kind == FINISH else INVALID_ACTION
    return {"status": status, "result": action.answer if action.kind == FINISH else None,
            "history": history_from_calls(text, calls, run["content"]), "runs": [run_summary(1, run)],
            "calls": [{k: v for k, v in c.items() if k != "reply"} for c in calls]}


def make_record(task: Task, outcome: dict, config: Config, api_base: str, fingerprint: dict,
                worker: int) -> dict:
    credits = outcome["runs"][0]["credits_used"]
    return {"task_id": task.id, "task_type": task.type, "config": config.name,
            "room_id": config.room, "deployment_id": config.deployment, "model": config.model,
            "reasoning_effort": config.reasoning_effort, "status": outcome["status"],
            "result": outcome["result"], "n_rounds": len(outcome["calls"]) + 1, "max_rounds": None,
            "n_calls": len(outcome["calls"]), "worker": worker, "connector": CONNECTOR.format(worker),
            "credits_used": credits, "api_base": api_base, "fingerprint": fingerprint,
            "history": outcome["history"], "runs": outcome["runs"], "calls": outcome["calls"],
            "written_at": now_utc()}


def check_tools_config(config: Config, exact: bool = True) -> None:
    """La config a-t-elle les outils MCP de MedAgentBench ? exact=False : avec d'autres outils en plus
    (« workspace:read_write+mcp:medagentbench », mab/memory_tools.py)."""
    parts = (config.tools or "").split("+")
    if (config.tools != TOOLS) if exact else (TOOLS not in parts):
        raise ValueError(f"config {config.name!r} : tools {config.tools!r}, attendu {TOOLS!r} "
                         "(la créer avec « mab.tool_loop deploy » ou « mab.memory_tools deploy »)")


def preflight(tunnel: str, secret: str, http: httpx.Client | None = None) -> None:
    """Le serveur MCP répond-il à travers le tunnel, avec les 9 outils ? ValueError sinon (gratuit)."""
    http = http or httpx.Client(timeout=30)
    try:
        r = http.post(mcp_url(tunnel, secret, 0), headers={"Content-Type": "application/json",
                                                           "Accept": "application/json, text/event-stream"},
                      json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        data = [l[5:] for l in r.text.splitlines() if l.startswith("data:")]
        tools = json.loads(data[-1] if data else r.text)["result"]["tools"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as err:
        raise ValueError(f"serveur MCP injoignable à travers {tunnel} ({type(err).__name__}) : "
                         "serveur et tunnel lancés ?") from None
    if len(tools) != N_TOOLS:
        raise ValueError(f"le serveur MCP donne {len(tools)} outils au lieu de {N_TOOLS}")


# --- La campagne -----------------------------------------------------------------------------

def run_campaign(client: httpx.Client, config: Config, tasks: list[Task], *, out_path, calls_log: CallsLog,
                 fingerprint: dict, api_base: str = FHIR_API_BASE, workers: int = 1, sleep=None,
                 clock=now_ms) -> tuple[int, int]:
    """Fait passer les tâches pas encore faites, une à la fois par worker. Renvoie (enregistrées, en erreur)."""
    check_tools_config(config)
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers doit être entre 1 et {MAX_WORKERS} (reçu {workers})")
    out_path = Path(out_path)
    done, executions = load_done(out_path, config, fingerprint, {t.id for t in tasks})
    todo = [t for t in tasks if t.id not in done]
    if done:
        print(f"reprise : {len(done)} tâches déjà dans {out_path}, {len(todo)} à faire", file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path = errors_path_for(out_path)
    calls_log.skip_existing()
    free = queue.Queue()
    for w in range(1, workers + 1):
        free.put(w)
    stopping = threading.Event()
    if sleep is None:
        sleep = stopping.wait

    # Un seul essai par tâche : un run raté a pu appeler des outils avant d'échouer, et ses appels
    # se mêleraient à ceux du nouvel essai. La tâche en erreur est reprise au lancement suivant.
    def send(text: str, worker: int) -> dict:
        return run_once(client, config.room, config.deployment, text, config.model,
                        config.reasoning_effort, served_model=config.served_model, parent_id=None,
                        multi_call=True, connectors=[CONNECTOR.format(worker)])

    def attempt(task: Task):
        worker = free.get()          # un worker = un connecteur = une tâche à la fois
        try:
            return task, worker, play_task(task, send, calls_log, worker, clock), None
        except (TaskInterrupted, ServerUnreachable) as err:
            return task, worker, None, err
        except Exception as err:
            return task, worker, None, CampaignStopped(f"erreur imprévue dans {task.id} : {type(err).__name__}: {err}")
        finally:
            free.put(worker)

    state = {"ok": 0, "failed": 0, "consecutive": 0, "stop": None}

    def handle(result) -> bool:
        task, worker, outcome, err = result
        if err is None:
            ids = {r["execution_id"] for r in outcome["runs"]}
            if ids & executions:
                err = TaskInterrupted(f"execution_id déjà enregistré : {sorted(ids & executions)}")
            else:
                append_line(out_path, make_record(task, outcome, config, api_base, fingerprint, worker))
                executions.update(ids)
                state["ok"] += 1
                state["consecutive"] = 0
                print(f"[{state['ok'] + state['failed']}/{len(todo)}] {task.id} : {outcome['status']}, "
                      f"{len(outcome['calls'])} appel(s) d'outil (worker {worker})", file=sys.stderr)
                return False
        if isinstance(err, (ServerUnreachable, CampaignStopped)):
            state["stop"] = state["stop"] or err
            return True
        cause = err.__cause__
        if cause is not None and not (isinstance(cause, RunRejected) or is_retryable(cause)):
            state["stop"] = state["stop"] or cause      # 401, 404… : chaque tâche échouerait pareil
        append_line(errors_path, {"task_id": task.id, "config": config.name, "worker": worker,
                                  "deployment_id": config.deployment, "error_type": type(cause or err).__name__,
                                  "error": str(err), "detail": alive_detail(cause) if cause else None,
                                  "written_at": now_utc()})
        state["failed"] += 1
        state["consecutive"] += 1
        print(f"[{state['ok'] + state['failed']}/{len(todo)}] {task.id} : ERREUR {err}", file=sys.stderr)
        if state["consecutive"] >= MAX_CONSECUTIVE_FAILURES and state["stop"] is None:
            state["stop"] = CampaignStopped(f"{state['consecutive']} tâches en erreur d'affilée")
        return state["stop"] is not None

    run_tasks(todo, attempt, handle, workers=workers, stopping=stopping)
    if state["stop"] is not None:
        raise state["stop"]
    return state["ok"], state["failed"]


# --- Connecteurs ------------------------------------------------------------------------------

def declare_connectors(client: httpx.Client, config: Config, tunnel: str, secret: str, workers: int,
                       sleep=time.sleep) -> str:
    """Déclare mab-w1…mab-wN dans le workspace de la room de la config. Renvoie le workspace."""
    r = client.get(f"/threads/{config.room}")
    r.raise_for_status()
    ws = r.json()["workspace_id"]
    for w in range(1, workers + 1):
        r = client.post(f"/workspaces/{ws}/connectors", json={"name": CONNECTOR.format(w),
                                                              "url": mcp_url(tunnel, secret, w)})
        r.raise_for_status()
        body = r.json()
        if body.get("status") != "installed" or body.get("oauth_required"):
            raise DeployError(f"connecteur {CONNECTOR.format(w)} : réponse inattendue {body}")
        print(f"connecteur {CONNECTOR.format(w)} : {'créé' if body.get('created') else 'adresse remplacée'}")
    sleep(SETTLE_S)
    return ws


# --- Ligne de commande ------------------------------------------------------------------------

def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         mcp_http: httpx.Client | None = None, server_ok=None, sleep=None, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="MedAgentBench avec de vrais outils (MCP) sur Alive.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("connectors", "deploy", "run"):
        p = sub.add_parser(name)
        p.add_argument("--configs", default="configs.json")
    d = sub.choices["deploy"]
    d.add_argument("--name", required=True)
    d.add_argument("--workspace", required=True, help="un workspace aux moteurs d'Alive coupés (memory workspace)")
    d.add_argument("--model", required=True)
    d.add_argument("--reasoning-effort", default="none")
    d.add_argument("--agent", default=None)
    for name in ("connectors", "run"):
        p = sub.choices[name]
        p.add_argument("--config", required=True)
        p.add_argument("--tunnel", required=True, help="adresse du tunnel, https://….trycloudflare.com")
        p.add_argument("--secret-file", default=SECRET_FILE)
        p.add_argument("--workers", type=int, default=1)
    r = sub.choices["run"]
    r.add_argument("--calls-log", required=True, help="le journal du serveur MCP (tool_server --log)")
    r.add_argument("--out", required=True)
    r.add_argument("--tasks", default=TASKS_PATH)
    r.add_argument("--funcs", default=FUNCS_PATH)
    r.add_argument("--api-base", default=FHIR_API_BASE)
    which = r.add_mutually_exclusive_group()
    which.add_argument("--task", default=None)
    which.add_argument("--limit", type=int, default=None)
    which.add_argument("--per-type", type=int, default=None)
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            if args.command == "deploy":
                check_workspace(client, args.workspace)
                extra = {"agent": args.agent} if args.agent else {}
                config = deploy(client, args.configs, name=args.name, model=args.model, system_prompt="",
                                reasoning_effort=args.reasoning_effort, workspace=args.workspace,
                                tools=TOOLS, **extra)
                print(f"config {config.name!r} ajoutée : room {config.room}, déploiement {config.deployment}, "
                      f"tools {config.tools} (vérifié chez Alive : aucun outil Alive, aucun contexte)")
                return 0
            config = load_config(args.configs, args.config)
            check_tools_config(config, exact=args.command == "run")
            secret = Path(args.secret_file).read_text(encoding="utf-8").strip()
            if args.command == "connectors":
                if not 1 <= args.workers <= MAX_WORKERS:
                    raise ValueError(f"workers doit être entre 1 et {MAX_WORKERS}")
                preflight(args.tunnel, secret, mcp_http)
                ws = declare_connectors(client, config, args.tunnel, secret, args.workers, sleep or time.sleep)
                print(f"{args.workers} connecteur(s) dans {ws} ; ne plus y toucher pendant la campagne")
                return 0
            tasks = select_tasks(load_tasks(args.tasks), args.task, args.limit, args.per_type)
            fingerprint = tools_fingerprint(args.tasks, args.funcs)
            if not (server_ok or check_server)(args.api_base):
                raise ValueError(f"le serveur FHIR {args.api_base} ne répond pas (Docker lancé ?)")
            preflight(args.tunnel, secret, mcp_http)
            n_ok, n_failed = run_campaign(client, config, tasks, out_path=args.out, calls_log=CallsLog(args.calls_log),
                                          fingerprint=fingerprint, api_base=args.api_base,
                                          workers=args.workers, sleep=sleep)
        except (ValueError, OSError, DeployError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
        except (ServerUnreachable, CampaignStopped, httpx.HTTPStatusError) as err:
            print(f"ARRÊT : {err}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("INTERROMPU : relancer la même commande pour reprendre.", file=sys.stderr)
            return 130
    print(f"{n_ok} tâches enregistrées, {n_failed} en erreur à ce lancement -> {args.out}")
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
