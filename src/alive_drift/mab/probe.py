"""MedAgentBench après un préambule : chaque tâche posée après les mêmes N tâches d'historique (morceau 36).

Le préambule est une chaîne faite par chain.py (N tâches à la suite, une conversation).
Ici, chacune des autres tâches est posée sous la DERNIÈRE réponse du préambule, chacune
dans sa propre branche :

    préambule : U1(a) - … - A(FINISH a) - U1(b) - … - A(FINISH z)   <- fin du préambule
                                                       ├─ U1(tâche testée 1) - A - …
                                                       ├─ U1(tâche testée 2) - A - …
                                                       └─ …

Toutes les tâches testées voient donc exactement le même historique (profondeur N), puis
leur propre message, identique à celui d'une tâche faite à froid (loop.py). On compare
ensuite, tâche par tâche, « à froid » et « après le préambule ».

- Le préambule doit être fini (une seule chaîne, positions 1 à N, chaîne 0 de chain.py)
  et dans la room de la config : les tâches testées sont posées sous son dernier message.
- Tâches testées : toutes celles du fichier de tâches qui ne sont PAS dans le préambule.
- Chaque ligne : celle de loop.py, plus start_parent (fin du préambule), depth (N),
  prefix_file et prefix_hash (empreinte du préambule), vérifiés à la reprise.
- Le reste (reprise, journal d'erreurs, arrêts) : celui de loop.py.

    uv run python -m alive_drift.mab.probe --config P54mini --prefix outputs/mab/P54mini_prefix.jsonl --out outputs/mab/P54mini.jsonl --limit 5
"""

import argparse
import sys
from pathlib import Path
from typing import Callable

import httpx

from alive_drift.client import TOKEN_HELP, find_token, make_client
from alive_drift.config import Config, load_config
from alive_drift.files import read_records
from alive_drift.mab.fhir import ServerUnreachable, check_server
from alive_drift.mab.loop import MAX_ROUNDS, run_campaign
from alive_drift.mab.tasks import (FHIR_API_BASE, FUNCS_PATH, TASKS_PATH, Task, file_hash, load_funcs,
                                   load_tasks, tasks_fingerprint)
from alive_drift.pool import MAX_WORKERS
from alive_drift.recorder import CampaignStopped


def read_prefix(prefix_path, config: Config, fingerprint: dict) -> list[dict]:
    """Les lignes du préambule, vérifiées : une seule chaîne complète de chain.py, de cette config.

    Lève ValueError si le fichier est vide, vient d'une autre config ou room, d'autres
    tâches, contient plusieurs chaînes, ou si la chaîne n'est pas complète et dans l'ordre.
    """
    rows = [rec for _, rec in read_records(Path(prefix_path))]
    if not rows:
        raise ValueError(f"{prefix_path} : préambule vide ou absent")
    for rec in rows:
        for field, expected in (("config", config.name), ("room_id", config.room),
                                ("deployment_id", config.deployment), ("model", config.model),
                                ("reasoning_effort", config.reasoning_effort), ("fingerprint", fingerprint)):
            if rec.get(field) != expected:
                raise ValueError(f"{prefix_path} : {field} {rec.get(field)!r}, attendu {expected!r}")
    if {rec.get("chain") for rec in rows} != {0}:
        raise ValueError(f"{prefix_path} : le préambule doit être la chaîne 0 seule (chain.py --chains 1)")
    length = rows[0].get("chain_length")
    if [rec.get("position") for rec in rows] != list(range(1, len(rows) + 1)) or len(rows) != length:
        raise ValueError(f"{prefix_path} : préambule incomplet ({len(rows)} tâches écrites sur {length}) : "
                         "finir la chaîne avant de poser des tâches dessous")
    return rows


def tasks_after_prefix(tasks: list[Task], prefix: list[dict], limit: int | None = None) -> list[Task]:
    """Les tâches qui ne sont pas dans le préambule, dans l'ordre du fichier (les N premières si limit)."""
    if limit is not None and limit < 1:
        raise ValueError(f"limit doit valoir au moins 1 (reçu {limit})")
    seen = {rec["task_id"] for rec in prefix}
    rest = [t for t in tasks if t.id not in seen]
    return rest if limit is None else rest[:limit]


def prefix_fields(prefix_path, prefix: list[dict]) -> tuple[str, dict]:
    """(fin du préambule, champs ajoutés à chaque ligne et vérifiés à la reprise)."""
    end = prefix[-1]["runs"][-1]["message_id"]
    if not (isinstance(end, str) and end.startswith("mg-")):
        raise ValueError(f"{prefix_path} : dernier message du préambule {end!r} illisible")
    return end, {"depth": len(prefix), "prefix_file": Path(prefix_path).name,
                 "prefix_hash": file_hash(prefix_path)}


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         fhir: Callable[[str], dict] | None = None, server_ok: Callable[[str], bool] | None = None,
         sleep=None, env_file=".env") -> int:
    parser = argparse.ArgumentParser(description="MedAgentBench : chaque tâche posée après le même préambule.")
    parser.add_argument("--config", required=True, help="config de l'agent (celle du préambule)")
    parser.add_argument("--configs", default="configs.json")
    parser.add_argument("--prefix", required=True, help="le préambule, sortie de chain.py --chains 1")
    parser.add_argument("--out", required=True, help="ex. outputs/mab/P54mini.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="seulement les N premières tâches testées (essai)")
    parser.add_argument("--tasks", default=TASKS_PATH)
    parser.add_argument("--funcs", default=FUNCS_PATH)
    parser.add_argument("--api-base", default=FHIR_API_BASE, help="adresse du serveur FHIR")
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS, help="tours au plus par tâche (défaut 8)")
    parser.add_argument("--workers", type=int, default=1, help=f"tâches en même temps (1 à {MAX_WORKERS})")
    args = parser.parse_args(argv)

    token = find_token(env_file)
    if not token:
        print(TOKEN_HELP, file=sys.stderr)
        return 2
    try:
        if Path(args.out).resolve() == Path(args.prefix).resolve():
            raise ValueError("--out ne peut pas être le fichier du préambule")
        config = load_config(args.configs, args.config)
        fingerprint = tasks_fingerprint(args.tasks, args.funcs)
        prefix = read_prefix(args.prefix, config, fingerprint)
        tasks = tasks_after_prefix(load_tasks(args.tasks), prefix, args.limit)
        end, extra = prefix_fields(args.prefix, prefix)
        funcs = load_funcs(args.funcs)
    except (ValueError, OSError) as err:
        print(f"REFUS : {err}", file=sys.stderr)
        return 2
    if not (server_ok or check_server)(args.api_base):
        print(f"REFUS : le serveur FHIR {args.api_base} ne répond pas (Docker lancé ?)", file=sys.stderr)
        return 2
    print(f"préambule : {len(prefix)} tâches, fin {end} ; {len(tasks)} tâches à poser dessous", file=sys.stderr)
    with make_client(token, transport) as client:
        try:
            n_ok, n_failed = run_campaign(client, config, tasks, funcs, out_path=args.out,
                                          fingerprint=fingerprint, api_base=args.api_base,
                                          max_rounds=args.max_rounds, workers=args.workers,
                                          fhir=fhir, sleep=sleep, start_parent=end, extra=extra)
        except (ValueError, OSError) as err:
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
