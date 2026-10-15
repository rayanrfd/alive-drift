"""EXPÉRIENCE (branche exp-sans-critere-3, non relue, non testée, à ne pas fusionner).

Recalcule la note de chaque réponse SANS certains critères, à partir des
scores déjà calculés (outputs/scores/<run>/<config>.jsonl, champ "criteria"),
puis écrit les fichiers d'entrée de Richter comme export_richter.

    python3 exp/sans_critere.py --scores-dir outputs/scores/jury3 \\
        --drop complex_responses_detailed_appropriate --h1 B \\
        --out-dir outputs/richter/jury3_sans3

Note d'une réponse = moyenne des critères restants qui ont une valeur (None si
aucun). L'empreinte du jury inclut la liste des critères retirés. Aucune
dépendance hors bibliothèque standard ; aucun appel à Alive.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--scores-dir", required=True)
    p.add_argument("--drop", nargs="+", required=True, help="noms des critères à retirer")
    p.add_argument("--h1", default="B")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"REFUS : {out_dir} existe déjà", file=sys.stderr)
        return 2
    names = {"A": "a_hb", "A_bis": "a_bis_hb", args.h1: "b_hb"}
    out, juries = {}, set()
    for config, target in names.items():
        rows = [json.loads(line) for line in open(Path(args.scores_dir) / f"{config}.jsonl", encoding="utf-8")]
        for row in rows:
            if row["config"] != config:
                raise SystemExit(f"{config} : ligne d'une autre config")
            missing = [d for d in args.drop if d not in row["criteria"]]
            if missing:
                raise SystemExit(f"critère inconnu : {missing}")
            juries.add((tuple(row["judges"]), row["grid"]))
        out[target] = (config, rows)
    if len(juries) != 1:
        raise SystemExit(f"pas le même jury partout : {juries}")
    (judges, grid), = juries
    fingerprint = hashlib.sha256(json.dumps(
        {"judges": list(judges), "grid": grid, "dropped": sorted(args.drop)}).encode()).hexdigest()[:12]
    out_dir.mkdir(parents=True)
    for target, (config, rows) in out.items():
        kept, scores = 0, []
        with open(out_dir / f"{target}_clinical_adequacy.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                values = [v for k, v in row["criteria"].items() if k not in args.drop and v is not None]
                score = sum(values) / len(values) if values else None
                if score is not None:
                    scores.append(score)
                f.write(json.dumps({"id": int(row["question_id"]), "clinical_adequacy": score,
                                    "jury_fingerprint": fingerprint, "config": config,
                                    "dropped": sorted(args.drop)}) + "\n")
        old = [r["score"] for r in rows if r["score"] is not None]
        print(f"{target:9} ({config:5}) {len(rows)} questions ; moyenne {sum(old)/len(old):.3f} "
              f"-> {sum(scores)/len(scores):.3f} sans {len(args.drop)} critère(s) ; "
              f"{len(rows) - len(scores)} sans score")
    print(f"empreinte : {fingerprint} -> {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
