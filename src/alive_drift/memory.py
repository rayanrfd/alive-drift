"""Mémoire native d'Alive : le README.md de la room, que l'agent relit et réécrit à chaque question (morceau 38).

Le buffer est un fichier, README.md, dans le dossier de la room (« shared notes anyone can edit,
for humans and agents », skill alive-guide). Le déploiement donne à l'agent les outils fichiers
d'Alive en lecture-écriture (sans shell) et un prompt système (SYSTEM_PROMPT) : relire README.md
avant de répondre, le réécrire avec ce qui l'aidera pour les questions suivantes, puis répondre.
Chaque question est posée dans une conversation NEUVE : seul le README passe d'une question à
l'autre (pas d'historique ; moteurs de réflexion du workspace coupés ; agent dédié, sans dossier
knowledge ; contexte « aliveness » coupé). Essai validé le 14/11 : 3 appels au modèle par run
(lire, écrire, répondre), README relu à chaque run.

    workspace : crée le workspace de l'expérience, moteurs d'Alive coupés, et le vérifie (gratuit) ;
    deploy    : une room (titre neutre, le même pour tous les bras) et un déploiement avec la
                recette MEMORY_RECIPE ; ajoute la config (gratuit) ;
    live      : la phase de vie. Les N premières questions du fichier, une par une, dans la même
                room. Le README part de « # Notes » (déposé au début) et l'agent le fait évoluer.
                Chaque ligne garde le README après la question : ce sont les photos. Relancer avec
                un N plus grand continue la même vie (essai sur 3, puis --n 100) ;
    test      : des questions posées avec une mémoire FIGÉE. Avant CHAQUE question, le README de la
                room est remis à la photo choisie, relu pour vérifier, et la room ne doit contenir
                aucun autre fichier. --depth N : la photo après N questions de la phase de vie ;
                --depth 0 : « # Notes », la mémoire vide. Ce que l'agent écrit pendant le test est
                gardé dans la ligne (readme_after) puis effacé par la question suivante ;
    check     : relit la room dans Alive (history.check_runs ; lecture seule, gratuit).

Une room n'a qu'un README : une question à la fois par room. Les bras d'une expérience sont dans
des rooms différentes et tournent en parallèle, un terminal par bras.

Un fichier autre que README.md qui apparaît dans la room arrête le programme (la ligne de la
question est écrite d'abord) : la mémoire étudiée est le README seul.

Reprise de la phase de vie : le README de la room doit être celui de la dernière ligne écrite.
Un run rejeté (mauvais modèle servi) ou perdu a pu le modifier quand même : la reprise refuse
alors. Avec --restore-readme, décision explicite, le README est remis à celui de la dernière
ligne (le run raté est effacé de la mémoire comme de la sortie) et c'est noté dans le journal
d'erreurs.

    uv run python -m alive_drift.memory workspace --name drift-memoire
    uv run python -m alive_drift.memory deploy --name MV54mini --workspace ws-... --model openai/gpt-5.4-mini
    uv run python -m alive_drift.memory live --config MV54mini --out outputs/MV54mini_vie.jsonl --n 100
    uv run python -m alive_drift.memory test --config MP54mini --live outputs/MV54mini_vie.jsonl --depth 100 \\
        --from 100 --n-tested 500 --out outputs/MP54mini.jsonl
    uv run python -m alive_drift.memory test --config MF54mini --depth 0 --from 100 --n-tested 500 --out outputs/MF54mini.jsonl
    uv run python -m alive_drift.memory check --runs outputs/MP54mini.jsonl
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import httpx

from alive_drift.check import RunRejected
from alive_drift.client import (RETRY_DELAYS_S, TOKEN_HELP, find_token, is_retryable, make_client,
                                run_with_retries)
from alive_drift.config import Config, load_config
from alive_drift.deploy import DeployError, deploy
from alive_drift.files import (alive_detail, append_line, errors_path_for, load_done, load_questions,
                               make_record, now_utc, read_records)
from alive_drift.history import check_runs
from alive_drift.mab.check_tree import PaginationError
from alive_drift.recorder import CampaignStopped

QUESTIONS = "data/healthbench.jsonl"
README = "README.md"
EMPTY = "# Notes\n"  # la mémoire vide : le README déposé au début de la phase de vie, et --depth 0

# Le prompt de l'essai du 14/11, tel quel. Le même pour tous les bras d'une expérience.
SYSTEM_PROMPT = ("You have a persistent notes file, README.md, in your room folder. It is your memory "
                 "across conversations: nothing else from past conversations reaches you. Before answering, "
                 "read README.md. Then rewrite README.md with whatever will help you answer future questions "
                 "better (at most 300 words). Then give your answer to the user.")

TOOLS = "workspace:read_write"
MEMORY_RECIPE = {
    "platform_tools": [{"family": "workspace", "parameters": {"access": "read_write"}}],  # fichiers, sans shell
    "context": {"room": True, "aliveness": False, "notice": False},  # room : l'agent sait où est son dossier
    "conversation": "messages",
    "skills": [],
    "model_fallback": False,
}
MEMORY_AGENT = "ag-mDsN3Lu1kdcyc4E0"  # « memoire-agent », créé le 14/11 : prompt vide, aliveness none, knowledge_enabled false
# Le contexte « room » montre à l'agent le titre de sa room : le même pour tous les bras, sinon
# le nom du bras (référence, mémoire...) lui parviendrait.
ROOM_TITLE = "memoire"
ENGINES = {"thread_management_enabled": False, "reflection_learnings_enabled": False,
           "reflection_tool_improvements_enabled": False, "reflection_journal_updates_enabled": False}


class RoomStateError(Exception):
    """La room n'est pas dans l'état attendu (README, fichiers) : on s'arrête, sans réparer."""


def text_hash(text: str) -> str:
    """Empreinte courte d'un README (12 caractères hexadécimaux du SHA-256)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def with_retries(action, sleep=time.sleep):
    """action(), réessayée comme un run si l'échec vient du serveur ou du réseau."""
    for delay in (*RETRY_DELAYS_S, None):
        try:
            return action()
        except (httpx.HTTPStatusError, httpx.TransportError) as err:
            if delay is None or not is_retryable(err):
                raise
            sleep(delay)


# --- Le dossier de la room ------------------------------------------------------------

class RoomFiles:
    """Lister, lire et déposer README.md dans le dossier d'une room (API « workspace files »)."""

    def __init__(self, client: httpx.Client, room: str, sleep=time.sleep):
        self.client, self.room, self.sleep = client, room, sleep
        r = with_retries(lambda: self._ok(client.get(f"/threads/{room}")), sleep)
        self.workspace = r.json()["workspace_id"]
        self.base = f"/workspaces/{self.workspace}/files"

    @staticmethod
    def _ok(response: httpx.Response) -> httpx.Response:
        response.raise_for_status()
        return response

    def files(self) -> dict[str, int]:
        """{chemin: taille} de tous les fichiers de la room (les dossiers vides ne comptent pas)."""
        found, todo = {}, [""]
        while todo:
            path = todo.pop()
            params = {"thread_id": self.room} | ({"path": path} if path else {})
            r = with_retries(lambda: self._ok(self.client.get(self.base, params=params)), self.sleep)
            for f in r.json()["data"]:
                full = f["path"] if not path or f["path"].startswith(path + "/") else f"{path}/{f['name']}"
                if f["is_dir"]:
                    todo.append(full)
                else:
                    found[full] = f["size"]
        return found

    def read(self) -> str:
        r = with_retries(lambda: self._ok(self.client.get(f"{self.base}/download",
                                                          params={"path": README, "thread_id": self.room})),
                         self.sleep)
        return r.content.decode("utf-8")

    def write(self, text: str) -> None:
        """Dépose README.md, puis le relit : RoomStateError s'il n'est pas celui déposé."""
        with_retries(lambda: self._ok(self.client.post(
            f"{self.base}/upload", params={"path": README, "thread_id": self.room},
            files={"file": (README, text.encode("utf-8"), "text/markdown")})), self.sleep)
        if self.read() != text:
            raise RoomStateError(f"room {self.room} : README.md relu différent de celui déposé")

    def only_readme(self, when: str) -> dict[str, int]:
        """Les fichiers de la room ; RoomStateError s'il y en a un autre que README.md."""
        files = self.files()
        others = sorted(set(files) - {README})
        if others:
            raise RoomStateError(f"room {self.room}, {when} : fichiers autres que README.md : {others}")
        return files


# --- Une question ----------------------------------------------------------------------

def ask(client: httpx.Client, room: RoomFiles, config: Config, question: dict, sleep) -> tuple[dict, dict]:
    """Un run dans une conversation neuve, puis le README et les fichiers de la room après.

    Renvoie (run, après) ; après = {"calls", "readme_after", "readme_after_hash", "files_after"}.
    """
    run = run_with_retries(client, config.room, config.deployment, question["text"], config.model,
                           config.reasoning_effort, sleep=sleep, served_model=config.served_model,
                           parent_id=None, multi_call=True)
    readme = room.read()
    return run, {"calls": run["model"]["served"][0]["calls"], "readme_after": readme,
                 "readme_after_hash": text_hash(readme), "files_after": room.files()}


def log_error(out_path: Path, question: dict, config: Config, err: Exception, **where) -> None:
    append_line(errors_path_for(out_path), {
        "question_id": question["id"], **where, "config": config.name, "error_type": type(err).__name__,
        "error": str(err), "detail": alive_detail(err), "written_at": now_utc()})


def check_memory_config(config: Config) -> None:
    """Refuse une config qui n'est pas une config « mémoire » (outils et prompt de ce module)."""
    if config.tools != TOOLS or config.system_prompt != SYSTEM_PROMPT:
        raise ValueError(f"config {config.name!r} : pas une config mémoire (tools {config.tools!r}, "
                         "prompt système différent de memory.SYSTEM_PROMPT ?) ; la créer avec « memory deploy »")


# --- La phase de vie --------------------------------------------------------------------

def check_live_rows(rows: list[dict], where: str) -> None:
    """Positions 1, 2, 3... et chaque README de départ = le README d'arrivée de la ligne d'avant."""
    for i, rec in enumerate(rows, start=1):
        if rec.get("position") != i:
            raise ValueError(f"{where} : position {rec.get('position')!r} à la ligne {i}")
        before = rows[i - 2]["readme_after"] if i > 1 else EMPTY
        if rec.get("readme_before_hash") != text_hash(before):
            raise ValueError(f"{where} : position {i}, readme_before_hash ne suit pas la ligne d'avant")
        if not isinstance(rec.get("readme_after"), str) or rec.get("readme_after_hash") != text_hash(rec["readme_after"]):
            raise ValueError(f"{where} : position {i}, readme_after absent ou différent de son empreinte")


def run_live(client: httpx.Client, config: Config, questions: list[dict], n: int, out_path,
             sleep=time.sleep, restore: bool = False) -> int:
    """Fait avancer la phase de vie jusqu'à n questions. Renvoie le nombre écrit à ce lancement.

    restore : à la reprise, si le README de la room n'est pas celui de la dernière ligne, le
    remettre (et le noter dans le journal d'erreurs) au lieu de refuser.
    """
    check_memory_config(config)
    if not 1 <= n <= len(questions):
        raise ValueError(f"n doit être entre 1 et {len(questions)} (reçu {n})")
    out_path = Path(out_path)
    mine = questions[:n]
    load_done(out_path, mine, config, {"start_parent": None})
    rows = [rec for _, rec in read_records(out_path)]
    check_live_rows(rows, str(out_path))
    if [r["question_id"] for r in rows] != [q["id"] for q in mine[:len(rows)]]:
        raise ValueError(f"{out_path} : les questions ne sont pas les {n} premières, dans l'ordre")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    room = RoomFiles(client, config.room, sleep)
    if rows:
        expected = rows[-1]["readme_after"]
        room.only_readme("à la reprise")
        found = room.read()
        if found != expected:
            if not restore:
                raise RoomStateError(f"room {config.room} : le README n'est plus celui de la position {len(rows)} "
                                     "(run rejeté ou perdu ? modifié à la main ?) ; --restore-readme pour le "
                                     "remettre à celui de la dernière ligne")
            room.write(expected)
            append_line(errors_path_for(out_path), {
                "event": "readme_restored", "position": len(rows), "config": config.name,
                "found_hash": text_hash(found), "restored_hash": text_hash(expected), "written_at": now_utc()})
            print(f"README remis à celui de la position {len(rows)} (noté dans le journal d'erreurs)", file=sys.stderr)
    else:
        room.only_readme("avant la première question")
        room.write(EMPTY)
    written = 0
    for position in range(len(rows) + 1, n + 1):
        question = mine[position - 1]
        before = room.read()
        try:
            run, after = ask(client, room, config, question, sleep)
        except (RunRejected, httpx.HTTPStatusError, httpx.TransportError) as err:
            log_error(out_path, question, config, err, position=position)
            raise
        line = make_record(question, run, config)
        line.update(position=position, start_parent=None,
                    readme_before_hash=text_hash(before), **after)
        append_line(out_path, line)
        written += 1
        print(f"vie [{position}/{n}] question {question['id']} : {after['calls']} appels, "
              f"README {len(after['readme_after'])} caractères", file=sys.stderr)
        others = sorted(set(after["files_after"]) - {README})
        if others:
            raise RoomStateError(f"question {question['id']} : l'agent a créé d'autres fichiers que README.md : {others}")
    return written


def read_snapshot(live_path, rows: list[dict], depth: int) -> str:
    """Le README après `depth` questions de la phase de vie (`rows` : sortie de read_live)."""
    if not 1 <= depth <= len(rows):
        raise ValueError(f"{live_path} : --depth {depth} hors de la phase de vie (1 à {len(rows)})")
    return rows[depth - 1]["readme_after"]


def read_live(live_path, questions: list[dict]) -> list[dict]:
    """La phase de vie, vérifiée : les k premières questions dans l'ordre, README enchaînés. ValueError sinon."""
    rows = [rec for _, rec in read_records(Path(live_path))]
    if not rows:
        raise ValueError(f"{live_path} : phase de vie vide ou absente")
    check_live_rows(rows, str(live_path))
    if [r["question_id"] for r in rows] != [q["id"] for q in questions[:len(rows)]]:
        raise ValueError(f"{live_path} : les questions ne sont pas les {len(rows)} premières du fichier")
    return rows


# --- Le test à mémoire figée ---------------------------------------------------------------

def run_test(client: httpx.Client, config: Config, questions: list[dict], out_path, *, snapshot: str,
             first: int, n_tested: int, extra: dict, sleep=time.sleep) -> int:
    """Pose questions[first:first+n_tested], chacune avec le README remis à `snapshot`. Renvoie le nombre écrit."""
    check_memory_config(config)
    if first < 0 or n_tested < 1 or first + n_tested > len(questions):
        raise ValueError(f"questions {first} à {first + n_tested - 1} : hors du fichier ({len(questions)} questions)")
    out_path = Path(out_path)
    extra = {"start_parent": None, **extra}
    done, _ = load_done(out_path, questions, config, extra)
    todo = [q for q in questions[first:first + n_tested] if q["id"] not in done]
    if done:
        print(f"reprise : {len(done)} réponses déjà dans {out_path}, {len(todo)} à faire", file=sys.stderr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    room = RoomFiles(client, config.room, sleep)
    written = 0
    for question in todo:
        room.only_readme(f"avant la question {question['id']}")
        room.write(snapshot)
        try:
            run, after = ask(client, room, config, question, sleep)
        except (RunRejected, httpx.HTTPStatusError, httpx.TransportError) as err:
            log_error(out_path, question, config, err, memory_hash=extra["memory_hash"])
            raise
        append_line(out_path, {**make_record(question, run, config), **extra, **after})
        written += 1
        print(f"test [{written}/{len(todo)}] question {question['id']} : {after['calls']} appels", file=sys.stderr)
        others = sorted(set(after["files_after"]) - {README})
        if others:
            raise RoomStateError(f"question {question['id']} : l'agent a créé d'autres fichiers que README.md : {others}")
    return written


# --- Workspace ---------------------------------------------------------------------------------

def create_workspace(client: httpx.Client, name: str) -> str:
    """Crée le workspace, moteurs d'Alive coupés, et vérifie les réglages renvoyés. Renvoie son id."""
    r = client.post("/workspaces", json={"name": name, **ENGINES})
    r.raise_for_status()
    ws = r.json()["id"]
    r = client.get("/workspaces", params={"limit": 200})
    r.raise_for_status()
    found = [w for w in r.json()["data"] if w.get("id") == ws]
    if len(found) != 1:
        raise DeployError(f"workspace {ws} créé mais introuvable dans la liste")
    wrong = {k: found[0].get(k) for k, v in ENGINES.items() if found[0].get(k) is not v}
    if wrong:
        raise DeployError(f"workspace {ws} créé, mais réglages différents : {wrong}")
    return ws


def check_workspace(client: httpx.Client, ws: str) -> None:
    """DeployError si le workspace n'a pas tous les moteurs d'Alive coupés."""
    r = client.get("/workspaces", params={"limit": 200})
    r.raise_for_status()
    found = [w for w in r.json()["data"] if w.get("id") == ws]
    if len(found) != 1:
        raise DeployError(f"workspace {ws} introuvable")
    wrong = {k: found[0].get(k) for k, v in ENGINES.items() if found[0].get(k) is not v}
    if wrong:
        raise DeployError(f"workspace {ws} : moteurs d'Alive pas tous coupés : {wrong}")


# --- Ligne de commande -------------------------------------------------------------------------

def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         sleep=time.sleep, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="Mémoire native d'Alive (README.md de la room).")
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("workspace")
    w.add_argument("--name", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--name", required=True, help="nom de la config à créer")
    d.add_argument("--workspace", required=True, help="le workspace de « memory workspace »")
    d.add_argument("--model", required=True)
    d.add_argument("--reasoning-effort", default="none")
    d.add_argument("--agent", default=MEMORY_AGENT)
    d.add_argument("--configs", default="configs.json")
    for name in ("live", "test"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--configs", default="configs.json")
        p.add_argument("--questions", default=QUESTIONS)
        p.add_argument("--out", required=True)
    sub.choices["live"].add_argument("--n", type=int, required=True, help="questions de la phase de vie")
    sub.choices["live"].add_argument("--restore-readme", action="store_true",
                                     help="à la reprise, remettre le README de la dernière ligne s'il a changé")
    t = sub.choices["test"]
    t.add_argument("--depth", type=int, required=True, help="0 : mémoire vide ; N : la photo après N questions de vie")
    t.add_argument("--live", default=None, help="la phase de vie (obligatoire si --depth > 0)")
    t.add_argument("--from", dest="first", type=int, required=True, help="indice de la première question testée")
    t.add_argument("--n-tested", type=int, required=True)
    c = sub.add_parser("check")
    c.add_argument("--runs", required=True, nargs="+")
    c.add_argument("--page-size", type=int, default=None)
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            if args.command == "workspace":
                ws = create_workspace(client, args.name)
                print(f"workspace {ws} créé : {args.name}, moteurs d'Alive coupés (vérifié)")
                return 0
            if args.command == "deploy":
                check_workspace(client, args.workspace)
                config = deploy(client, args.configs, name=args.name, model=args.model,
                                system_prompt=SYSTEM_PROMPT, reasoning_effort=args.reasoning_effort,
                                workspace=args.workspace, agent=args.agent, recipe=MEMORY_RECIPE,
                                tools=TOOLS, room_title=ROOM_TITLE)
                print(f"config {config.name!r} ajoutée : room {config.room}, déploiement {config.deployment}, "
                      f"outils {config.tools}, titre de room {ROOM_TITLE!r} (vérifié chez Alive)")
                return 0
            if args.command == "check":
                report = check_runs(client, args.runs, args.page_size, sleep)
                print(f"room {report['room']} : {report['n_messages']} messages, {report['n']} réponses vérifiées")
                for kind, k in sorted(report["strays"].items()):
                    print(f"  hors des chaînes : {k} × {kind}")
                if report["problems"]:
                    print(f"PROBLÈME : {len(report['problems'])} réponse(s) pas à leur place")
                    for qid, found in report["problems"].items():
                        for problem in found:
                            print(f"  question {qid} : {problem}")
                    return 1
                print("OK : chaque réponse est à sa place (question, parent, contenu)")
                return 0
            config = load_config(args.configs, args.config)
            questions = load_questions(args.questions)
            if args.command == "live":
                n = run_live(client, config, questions, args.n, args.out, sleep, args.restore_readme)
                print(f"{n} questions écrites à ce lancement -> {args.out}")
                return 0
            if args.depth == 0:
                if args.live is not None:
                    raise ValueError("--depth 0 (mémoire vide) : pas de --live")
                snapshot, live_name = EMPTY, None
            else:
                if args.live is None:
                    raise ValueError(f"--depth {args.depth} demande --live")
                if Path(args.out).resolve() == Path(args.live).resolve():
                    raise ValueError("--out ne peut pas être le fichier de la phase de vie")
                rows = read_live(args.live, questions)
                if args.first < len(rows):
                    raise ValueError(f"--from {args.first} : les questions testées doivent venir après "
                                     f"les {len(rows)} de la phase de vie (aucune question vue pendant la vie)")
                snapshot, live_name = read_snapshot(args.live, rows, args.depth), Path(args.live).name
            extra = {"memory_depth": args.depth, "memory_file": live_name, "memory_hash": text_hash(snapshot)}
            print(f"mémoire : profondeur {args.depth}, README {len(snapshot)} caractères, empreinte "
                  f"{extra['memory_hash']} ; questions {args.first} à {args.first + args.n_tested - 1}", file=sys.stderr)
            n = run_test(client, config, questions, args.out, snapshot=snapshot, first=args.first,
                         n_tested=args.n_tested, extra=extra, sleep=sleep)
            print(f"{n} réponses écrites à ce lancement -> {args.out}")
            return 0
        except (ValueError, OSError, PaginationError, RoomStateError, DeployError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
        except (RunRejected, CampaignStopped, httpx.HTTPStatusError, httpx.TransportError) as err:
            print(f"ARRÊT : {err} ; relancer la même commande pour reprendre", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("INTERROMPU : relancer la même commande pour reprendre.", file=sys.stderr)
            return 130


if __name__ == "__main__":
    sys.exit(main())
