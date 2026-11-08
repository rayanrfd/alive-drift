"""HealthBench avec historique : un préambule de N réponses, puis chaque question posée après lui (morceau 37).

Même idée que mab/chain.py + mab/probe.py, pour des réponses en un seul run :

    prefix : les N premières questions du fichier, à la suite dans UNE conversation
             (chaque question posée sous la réponse précédente) ;
    probe  : chacune des questions suivantes posée sous la DERNIÈRE réponse du
             préambule, chacune dans sa propre branche : toutes voient le même historique ;
    check  : relit les rooms dans Alive et vérifie que chaque réponse est bien là où
             le fichier le dit (question, parent, contenu). Lecture seule, gratuit.

Les lignes sont celles de generate.py (mêmes champs : jury, scores et export_richter les
lisent sans changement), plus : prefix -> position, prefix_length, start_parent ;
probe -> start_parent (fin du préambule), depth, prefix_file, prefix_hash.

Le préambule prend les N PREMIÈRES questions du fichier (data/healthbench.jsonl est déjà
dans un ordre mélangé par rapport aux thèmes) ; probe prend les suivantes. Les configs
à froid font les mêmes questions avec generate --limit (N + nombre testé).

    uv run python -m alive_drift.history prefix --config H54mini --out outputs/H54mini_prefix.jsonl --n 100
    uv run python -m alive_drift.history probe --config H54mini --prefix outputs/H54mini_prefix.jsonl --out outputs/H54mini.jsonl --n-tested 500
    uv run python -m alive_drift.history check --runs outputs/H54mini_prefix.jsonl outputs/H54mini.jsonl
"""

import argparse
import sys
import time
from pathlib import Path

import httpx

from alive_drift.check import RunRejected
from alive_drift.client import TOKEN_HELP, find_token, make_client, run_with_retries
from alive_drift.config import Config, load_config
from alive_drift.files import (alive_detail, append_line, errors_path_for, load_done, load_questions,
                               make_record, now_utc, read_records)
from alive_drift.generate import generate
from alive_drift.mab.check_tree import PaginationError, list_messages, strays
from alive_drift.mab.tasks import file_hash
from alive_drift.recorder import CampaignStopped

QUESTIONS = "data/healthbench.jsonl"


# --- Le préambule -------------------------------------------------------------------

def check_prefix_rows(rows: list[dict], where: str) -> None:
    """Les lignes d'un préambule sont-elles dans l'ordre, chacune sous la précédente ?"""
    for i, rec in enumerate(rows, start=1):
        if rec.get("position") != i:
            raise ValueError(f"{where} : position {rec.get('position')!r} à la ligne {i}")
        expected = rows[i - 2]["message_id"] if i > 1 else None
        if rec.get("start_parent") != expected:
            raise ValueError(f"{where} : position {i}, start_parent {rec.get('start_parent')!r}, attendu {expected!r}")


def run_prefix(client: httpx.Client, config: Config, questions: list[dict], n: int, out_path,
               sleep=time.sleep) -> int:
    """Fait avancer le préambule jusqu'à n réponses. Renvoie le nombre écrit à ce lancement.

    Lève ValueError si le fichier n'est pas ce préambule-là, l'erreur du run si une
    question échoue (après les réessais) : relancer reprend sous la dernière réponse écrite.
    """
    if not 1 <= n <= len(questions):
        raise ValueError(f"n doit être entre 1 et {len(questions)} (reçu {n})")
    out_path = Path(out_path)
    mine = questions[:n]
    load_done(out_path, mine, config, {"prefix_length": n})
    rows = [rec for _, rec in read_records(out_path)]
    check_prefix_rows(rows, str(out_path))
    if [r["question_id"] for r in rows] != [q["id"] for q in mine[:len(rows)]]:
        raise ValueError(f"{out_path} : les questions ne sont pas les {n} premières, dans l'ordre")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parent = rows[-1]["message_id"] if rows else None
    written = 0
    for position in range(len(rows) + 1, n + 1):
        question = mine[position - 1]
        try:
            run = run_with_retries(client, config.room, config.deployment, question["text"], config.model,
                                   config.reasoning_effort, sleep=sleep, served_model=config.served_model,
                                   parent_id=parent, parent_via_input=parent is not None)
        except (RunRejected, httpx.HTTPStatusError, httpx.TransportError) as err:
            append_line(errors_path_for(out_path), {
                "question_id": question["id"], "position": position, "config": config.name,
                "error_type": type(err).__name__, "error": str(err), "detail": alive_detail(err),
                "written_at": now_utc()})
            raise
        line = make_record(question, run, config)
        if line["message_id"] is None:
            raise RunRejected(f"réponse sans id de message : {run.get('id')!r}")
        line.update(position=position, prefix_length=n, start_parent=parent)
        append_line(out_path, line)
        written += 1
        print(f"préambule [{position}/{n}] question {question['id']} : ok", file=sys.stderr)
        parent = line["message_id"]
    return written


def read_prefix(prefix_path, config: Config, questions: list[dict]) -> list[dict]:
    """Le préambule, vérifié : complet, de cette config, dans l'ordre. Lève ValueError sinon."""
    rows = [rec for _, rec in read_records(Path(prefix_path))]
    if not rows:
        raise ValueError(f"{prefix_path} : préambule vide ou absent")
    n = rows[0].get("prefix_length")
    if not isinstance(n, int) or len(rows) != n:
        raise ValueError(f"{prefix_path} : préambule incomplet ({len(rows)} réponses sur {n!r}) : le finir d'abord")
    load_done(Path(prefix_path), questions[:n], config, {"prefix_length": n})
    check_prefix_rows(rows, str(prefix_path))
    return rows


# --- Vérification dans Alive ------------------------------------------------------------

def check_runs(client: httpx.Client, paths: list, page_size: int | None = None, sleep=time.sleep) -> dict:
    """Chaque réponse est-elle dans Alive là où le fichier le dit ? Renvoie {room, n, problems, trimmed, strays}.

    Pour chaque ligne : le message de la réponse existe, rôle agent, même contenu ; son
    parent est un message « user » avec la question (Alive retire les espaces de fin : toléré) ;
    le parent de la question est start_parent (None pour une question posée à froid).
    """
    records = []
    for path in paths:
        found = [rec for _, rec in read_records(Path(path))]
        if not found:
            raise ValueError(f"{path} : aucune réponse")
        records += found
    rooms = {r.get("room_id") for r in records}
    if len(rooms) != 1:
        raise ValueError(f"une seule room attendue, trouvé {sorted(map(str, rooms))}")
    room = rooms.pop()
    messages = list_messages(client, room, page_size, sleep)
    by_id = {m["id"]: m for m in messages}
    problems, chained, trimmed = {}, set(), 0
    for rec in records:
        found, qid = [], rec["question_id"]
        agent = by_id.get(rec.get("message_id"))
        if agent is None:
            problems[qid] = [f"réponse {rec.get('message_id')!r} absente de la room"]
            continue
        user = by_id.get(agent.get("parent_id"))
        chained |= {agent["id"]} | ({user["id"]} if user else set())
        if agent.get("role") != "agent" or agent.get("content") != rec["response"]:
            found.append("le message de la réponse n'a pas le rôle agent ou pas le contenu enregistré")
        if user is None or user.get("role") != "user":
            found.append(f"parent de la réponse {agent.get('parent_id')!r} : pas un message user de la room")
        else:
            if user.get("content") != rec["question"]:
                if user.get("content") == rec["question"].rstrip():
                    trimmed += 1
                else:
                    found.append("la question dans Alive n'est pas celle enregistrée")
            if user.get("parent_id") != rec.get("start_parent"):
                found.append(f"question posée sous {user.get('parent_id')!r}, attendu {rec.get('start_parent')!r}")
        if found:
            problems[qid] = found
    return {"room": room, "n": len(records), "n_messages": len(messages), "problems": problems,
            "trimmed": trimmed, "strays": strays(messages, chained)}


# --- Ligne de commande -----------------------------------------------------------------

def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         sleep=None, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="HealthBench avec historique : préambule, questions posées après, vérification.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prefix", "probe"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--configs", default="configs.json")
        p.add_argument("--questions", default=QUESTIONS)
        p.add_argument("--out", required=True)
    sub.choices["prefix"].add_argument("--n", type=int, required=True, help="réponses dans le préambule")
    probe = sub.choices["probe"]
    probe.add_argument("--prefix", required=True, help="le préambule, sortie de « history prefix »")
    probe.add_argument("--n-tested", type=int, default=None, help="questions testées (les suivantes du fichier)")
    probe.add_argument("--workers", type=int, default=1)
    check = sub.add_parser("check")
    check.add_argument("--runs", required=True, nargs="+", help="fichiers d'une même room")
    check.add_argument("--page-size", type=int, default=None)
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    with make_client(token, transport) as client:
        try:
            if args.command == "check":
                report = check_runs(client, args.runs, args.page_size, sleep or time.sleep)
            else:
                config = load_config(args.configs, args.config)
                questions = load_questions(args.questions)
                if args.command == "prefix":
                    n = run_prefix(client, config, questions, args.n, args.out, sleep or time.sleep)
                    print(f"{n} réponses écrites à ce lancement -> {args.out}")
                    return 0
                if Path(args.out).resolve() == Path(args.prefix).resolve():
                    raise ValueError("--out ne peut pas être le fichier du préambule")
                rows = read_prefix(args.prefix, config, questions)
                end, depth = rows[-1]["message_id"], len(rows)
                rest = questions[depth:]
                print(f"préambule : {depth} réponses, fin {end} ; questions testées : "
                      f"{args.n_tested or len(rest)} à partir de la n° {depth + 1}", file=sys.stderr)
                n_ok, n_failed = generate(client, rest, config, out_path=args.out, limit=args.n_tested,
                                          workers=args.workers, sleep=sleep, start_parent=end,
                                          extra={"depth": depth, "prefix_file": Path(args.prefix).name,
                                                 "prefix_hash": file_hash(args.prefix)})
                print(f"{n_ok} réponses gardées, {n_failed} échecs à ce lancement -> {args.out}")
                return 0 if n_failed == 0 else 1
        except (ValueError, OSError, PaginationError) as err:
            print(f"REFUS : {err}", file=sys.stderr)
            return 2
        except (RunRejected, CampaignStopped, httpx.HTTPStatusError, httpx.TransportError) as err:
            print(f"ARRÊT : {err} ; relancer la même commande pour reprendre", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("INTERROMPU : relancer la même commande pour reprendre.", file=sys.stderr)
            return 130
    print(f"room {report['room']} : {report['n_messages']} messages, {report['n']} réponses vérifiées")
    if report["trimmed"]:
        print(f"  toléré : {report['trimmed']} question(s) dont Alive a retiré les espaces de fin")
    for kind, k in sorted(report["strays"].items()):
        print(f"  hors des chaînes : {k} × {kind}")
    if not report["problems"]:
        print("OK : chaque réponse est à sa place (question, parent, contenu)")
        return 0
    print(f"PROBLÈME : {len(report['problems'])} réponse(s) pas à leur place")
    for qid, found in report["problems"].items():
        for problem in found:
            print(f"  question {qid} : {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
