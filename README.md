# alive-drift

Mesure de dérive d'agents LLM médicaux, construite uniquement autour d'Alive.
Dépôt indépendant : aucun import de `drift-audit`, `healthbench_judges` ou `pipeline`.

## Contenu

- `src/alive_drift/alive.py` : client Alive. Monte l'environnement de mesure
  (workspace sans évolution des agents, room, agent, déploiement) et lance un
  run. Un run servi autrement que demandé (autre modèle, fallback autorisé,
  plusieurs appels, autre effort de raisonnement) est rejeté.

## Tests

Aucun appel réseau : un faux serveur remplace Alive.

```zsh
uv run pytest -q
```

## Jeton

`export ALIVE_TOKEN=...` avant tout appel réel. Jamais dans un fichier commité.
