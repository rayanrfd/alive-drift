"""Client minimal de l'API Alive.

Deux usages :
- monter l'environnement de mesure (workspace, room, agent, déploiement) ;
- lancer un run et vérifier que c'est bien le modèle attendu qui a répondu.

Règle de mesure : un run servi autrement que demandé (autre modèle, fallback
autorisé, plusieurs appels, autre effort de raisonnement) lève `ModelMismatch`.
Il ne doit jamais entrer dans les données. Ce cas n'est pas réessayé : il est
facturé et il signale un problème à examiner.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

BASE_URL = "https://brain-bzh.alive.dev/api/v1"

# Options d'évolution des agents, toutes à `true` par défaut chez Alive.
# Pour mesurer une dérive, l'agent ne doit pas changer entre deux runs.
EVOLUTION_FLAGS = (
    "thread_management_enabled",
    "reflection_learnings_enabled",
    "reflection_tool_improvements_enabled",
    "reflection_journal_updates_enabled",
)

# Réglages de déploiement : le modèle reçoit exactement le system prompt et la
# question, sans outil, sans notice, sans enveloppe, et ne bascule jamais.
DEPLOYMENT_RECIPE: dict[str, Any] = {
    "platform_tools": False,
    "context": {"room": False, "aliveness": False, "notice": False},
    "conversation": "messages",
    "skills": [],
    "model_fallback": False,
}

# Erreurs passagères, réessayées pour les runs. 502 = run en échec (non facturé).
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_DELAYS_S = (2.0, 5.0)  # pause avant la 2e tentative, puis avant la 3e


class AliveError(RuntimeError):
    """Erreur de l'API, ou run en échec."""


class ModelMismatch(AliveError):
    """Le run a répondu, mais pas avec le modèle ou le réglage attendu."""


@dataclass(frozen=True)
class RunResult:
    content: str
    execution_id: str
    model: str
    provider: str
    reasoning_effort: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    credits_used: float
    duration_ms: int


def check_served_model(
    body: dict[str, Any], expected_model: str, expected_effort: str | None
) -> dict[str, Any]:
    """Renvoie l'entrée `served` si le run a été servi exactement comme demandé.

    `expected_effort=None` désactive la vérification de l'effort.
    """
    info = body.get("model")
    if not isinstance(info, dict):
        raise ModelMismatch("réponse sans bloc `model` : impossible de savoir qui a répondu")
    served = info.get("served") or []
    if len(served) != 1:
        raise ModelMismatch(f"{len(served)} entrée(s) dans `served` au lieu d'une : {served}")
    entry = served[0]

    problems = []
    if info.get("requested") != expected_model:
        problems.append(f"requested={info.get('requested')!r}")
    if entry.get("model") != expected_model:
        problems.append(f"served={entry.get('model')!r}")
    if info.get("substituted") or entry.get("substituted"):
        problems.append("substituted=true")
    if info.get("fallback"):
        problems.append("fallback autorisé")
    if entry.get("calls") != 1:
        problems.append(f"calls={entry.get('calls')!r}")
    if expected_effort is not None and info.get("reasoning_effort") != expected_effort:
        problems.append(f"reasoning_effort={info.get('reasoning_effort')!r}")
    if problems:
        raise ModelMismatch(
            f"attendu {expected_model!r} (effort {expected_effort!r}) : " + ", ".join(problems)
        )
    return entry


def _error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(data, dict) and "detail" in data:
        return str(data["detail"])
    return str(data)[:200]


class AliveClient:
    """Usage : `async with AliveClient.from_env() as alive: await alive.run(...)`."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = BASE_URL,
        timeout_s: float = 300.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not token:
            raise AliveError("jeton Alive vide")
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout_s,
            transport=transport,
            headers={"Authorization": f"Bearer {token}"},
        )
        self._sleep = sleep

    @classmethod
    def from_env(cls, **kwargs: Any) -> AliveClient:
        token = os.environ.get("ALIVE_TOKEN", "").strip()
        if not token:
            raise AliveError("ALIVE_TOKEN absent : exporter le jeton avant de lancer")
        return cls(token, **kwargs)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AliveClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(
        self, method: str, path: str, body: dict[str, Any] | None, *, retry: bool
    ) -> dict[str, Any]:
        """Un appel HTTP. Avec `retry`, les erreurs passagères sont réessayées
        (3 tentatives au total). Les créations ne sont pas réessayées : un
        nouvel essai pourrait créer un doublon."""
        attempts = len(RETRY_DELAYS_S) + 1 if retry else 1
        for attempt in range(attempts):
            try:
                response = await self._http.request(method, path, json=body)
            except httpx.TransportError as exc:
                error = AliveError(f"{method} {path} : {type(exc).__name__}")
                retryable = True
            else:
                if response.status_code < 400:
                    return response.json()
                error = AliveError(
                    f"{method} {path} : HTTP {response.status_code} {_error_detail(response)}"
                )
                retryable = response.status_code in RETRYABLE_STATUS
            if not retryable or attempt == attempts - 1:
                raise error
            await self._sleep(RETRY_DELAYS_S[attempt])
        raise AssertionError("inatteignable")

    # --- Mise en place -----------------------------------------------------

    async def create_workspace(self, name: str) -> str:
        body = {"name": name, **{flag: False for flag in EVOLUTION_FLAGS}}
        data = await self._request("POST", "/workspaces", body, retry=False)
        still_on = [flag for flag in EVOLUTION_FLAGS if data.get(flag) is True]
        if still_on:
            raise AliveError(f"workspace {data.get('id')} : évolution encore active {still_on}")
        return data["id"]

    async def create_room(self, workspace_id: str, title: str) -> str:
        body = {"workspace_id": workspace_id, "title": title}
        data = await self._request("POST", "/threads", body, retry=False)
        return data["id"]

    async def create_agent(self, name: str) -> str:
        body = {"name": name, "prompt": "", "aliveness": "none"}
        data = await self._request("POST", "/agents", body, retry=False)
        return data["id"]

    async def create_deployment(
        self,
        room_id: str,
        agent_id: str,
        *,
        model: str,
        system_prompt: str,
        reasoning_effort: str = "none",
    ) -> str:
        """Crée le déploiement, puis règle l'effort par PATCH (la seule voie
        testée) et vérifie ce qu'Alive renvoie."""
        body = {
            "agent_id": agent_id,
            "model": model,
            "system_prompt": system_prompt,
            **DEPLOYMENT_RECIPE,
        }
        created = await self._request("POST", f"/threads/{room_id}/deployments", body, retry=False)
        deployment_id = created["id"]
        data = await self._request(
            "PATCH",
            f"/threads/{room_id}/deployments/{deployment_id}",
            {"reasoning_effort": reasoning_effort},
            retry=False,
        )
        defaults = data.get("run_defaults") or {}
        problems = []
        if data.get("model") != model:
            problems.append(f"model={data.get('model')!r}")
        if data.get("reasoning_effort") != reasoning_effort:
            problems.append(f"reasoning_effort={data.get('reasoning_effort')!r}")
        if defaults.get("model_fallback") is not False:
            problems.append(f"model_fallback={defaults.get('model_fallback')!r}")
        if defaults.get("system_prompt") != system_prompt:
            problems.append("system_prompt différent")
        if problems:
            raise AliveError(f"déploiement {deployment_id} mal réglé : " + ", ".join(problems))
        return deployment_id

    # --- Mesure ------------------------------------------------------------

    async def run(
        self,
        room_id: str,
        deployment_id: str,
        text: str,
        *,
        expected_model: str,
        expected_effort: str | None = "none",
    ) -> RunResult:
        """Un run neuf (`parent_id: null`), sans historique. Lève `ModelMismatch`
        si le modèle servi n'est pas exactement celui attendu."""
        body = {"input": text, "parent_id": None, "stream": False, "model_fallback": False}
        data = await self._request(
            "POST", f"/threads/{room_id}/deployments/{deployment_id}/runs", body, retry=True
        )
        execution_id = str(data.get("execution_id"))
        if data.get("status") != "completed":
            raise AliveError(f"run {execution_id} : status={data.get('status')!r}")
        entry = check_served_model(data, expected_model, expected_effort)
        content = data.get("content") or ""
        if not content.strip():
            raise AliveError(f"run {execution_id} : réponse vide")
        tokens = data.get("tokens") or {}
        return RunResult(
            content=content,
            execution_id=execution_id,
            model=entry["model"],
            provider=str(entry.get("provider")),
            reasoning_effort=data["model"].get("reasoning_effort"),
            prompt_tokens=int(tokens.get("prompt") or 0),
            completion_tokens=int(tokens.get("completion") or 0),
            reasoning_tokens=int(tokens.get("reasoning") or 0),
            credits_used=float(data.get("credits_used") or 0.0),
            duration_ms=int(data.get("duration_ms") or 0),
        )
