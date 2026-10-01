"""Tests du client Alive.

Un faux serveur (`httpx.MockTransport`) remplace l'API : le vrai code httpx du
client s'exécute, mais rien ne part sur le réseau et rien n'est facturé. Les
réponses simulées reprennent la forme exacte observée sur Alive le 01/10/2026.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from alive_drift.alive import (
    DEPLOYMENT_RECIPE,
    EVOLUTION_FLAGS,
    RETRY_DELAYS_S,
    AliveClient,
    AliveError,
    ModelMismatch,
)

TOKEN = "header.payload.signature"
MODEL = "openai/gpt-4.1-mini"
ROOM, DEPLOYMENT = "th-room", "dp-dep"
RUN_PATH = f"/api/v1/threads/{ROOM}/deployments/{DEPLOYMENT}/runs"


def run_body(**overrides: object) -> dict:
    """Réponse d'un run réussi, telle qu'Alive la renvoie avec `stream: false`."""
    body = {
        "id": "mg-1",
        "parent_id": "mg-0",
        "execution_id": "ex-1",
        "role": "agent",
        "status": "completed",
        "content": "Bonjour",
        "credits_used": 0.000446,
        "started_at": 1790871469093,
        "completed_at": 1790871470370,
        "duration_ms": 1277,
        "tokens": {"prompt": 27, "completion": 2, "reasoning": 0},
        "model": {
            "requested": MODEL,
            "served": [{"model": MODEL, "provider": "OpenAI", "calls": 1, "substituted": False}],
            "substituted": False,
            "fallback": False,
            "reasoning_effort": "none",
        },
    }
    body.update(overrides)
    return body


class FakeAlive:
    """Faux serveur : rejoue des réponses dans l'ordre et garde les requêtes reçues.
    Une exception dans la liste simule une panne réseau."""

    def __init__(self, *responses: tuple[int, dict] | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body)

    def body(self, index: int) -> dict:
        return json.loads(self.requests[index].content)


def make_client(fake: FakeAlive, pauses: list[float] | None = None) -> AliveClient:
    async def record_pause(seconds: float) -> None:
        if pauses is not None:
            pauses.append(seconds)

    return AliveClient(TOKEN, transport=httpx.MockTransport(fake), sleep=record_pause)


def do_run(fake: FakeAlive, pauses: list[float] | None = None, **kwargs: object):
    async def go():
        async with make_client(fake, pauses) as alive:
            return await alive.run(ROOM, DEPLOYMENT, "Say OK", expected_model=MODEL, **kwargs)

    return asyncio.run(go())


# --- Un run normal ----------------------------------------------------------


def test_run_sends_a_fresh_pinned_run_and_reads_the_result() -> None:
    """La requête démarre une conversation neuve, sans stream, fallback interdit,
    et le résultat reprend le modèle servi, le provider et la consommation."""
    fake = FakeAlive((200, run_body()))
    result = do_run(fake)

    request = fake.requests[0]
    assert request.method == "POST"
    assert request.url.path == RUN_PATH
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert fake.body(0) == {
        "input": "Say OK",
        "parent_id": None,
        "stream": False,
        "model_fallback": False,
    }
    assert result.content == "Bonjour"
    assert result.execution_id == "ex-1"
    assert (result.model, result.provider, result.reasoning_effort) == (MODEL, "OpenAI", "none")
    assert (result.prompt_tokens, result.completion_tokens, result.reasoning_tokens) == (27, 2, 0)
    assert result.credits_used == pytest.approx(0.000446)
    assert result.duration_ms == 1277


# --- Un run servi autrement que demandé est rejeté, sans nouvel essai -------


def _served(**entry: object) -> dict:
    base = {"model": MODEL, "provider": "OpenAI", "calls": 1, "substituted": False}
    base.update(entry)
    return base


def _model_block(**changes: object) -> dict:
    block = run_body()["model"]
    block.update(changes)
    return block


MISMATCHES = {
    # Le cas du 30/09 : le modèle demandé a basculé sur Gemini.
    "bascule sur gemini": _model_block(
        served=[_served(model="google/gemini-3.1-flash-lite", substituted=True)], substituted=True
    ),
    "autre modèle demandé": _model_block(requested="openai/gpt-4.1"),
    "deux modèles ont répondu": _model_block(
        served=[_served(), _served(model="google/gemini-3.1-flash-lite")]
    ),
    "aucun modèle servi": _model_block(served=[]),
    "plusieurs appels": _model_block(served=[_served(calls=2)]),
    "fallback autorisé": _model_block(fallback=True),
    "raisonnement actif": _model_block(reasoning_effort="high"),
}


@pytest.mark.parametrize("case", sorted(MISMATCHES))
def test_run_served_differently_is_rejected_and_not_retried(case: str) -> None:
    fake = FakeAlive((200, run_body(model=MISMATCHES[case])), (200, run_body()))
    with pytest.raises(ModelMismatch):
        do_run(fake)
    assert len(fake.requests) == 1  # facturé et suspect : on ne relance pas


def test_run_without_model_block_is_rejected() -> None:
    """Sans bloc `model`, on ne sait pas qui a répondu : la réponse est inutilisable."""
    body = run_body()
    del body["model"]
    with pytest.raises(ModelMismatch, match="bloc `model`"):
        do_run(FakeAlive((200, body)))


def test_rejection_message_names_what_went_wrong() -> None:
    """Le message dit quel modèle a répondu, pour le journal."""
    fake = FakeAlive((200, run_body(model=MISMATCHES["bascule sur gemini"])))
    with pytest.raises(ModelMismatch, match="gemini-3.1-flash-lite") as caught:
        do_run(fake)
    assert "substituted=true" in str(caught.value)


def test_effort_check_can_be_disabled() -> None:
    """`expected_effort=None` : on accepte l'effort renvoyé, et on l'enregistre."""
    fake = FakeAlive((200, run_body(model=_model_block(reasoning_effort="low"))))
    result = do_run(fake, expected_effort=None)
    assert result.reasoning_effort == "low"


def test_failed_status_is_an_error_not_a_mismatch() -> None:
    body = run_body(status="error")
    with pytest.raises(AliveError, match="status='error'") as caught:
        do_run(FakeAlive((200, body)))
    assert not isinstance(caught.value, ModelMismatch)


@pytest.mark.parametrize("content", ["", "   \n", None])
def test_empty_answer_is_rejected(content: object) -> None:
    with pytest.raises(AliveError, match="réponse vide"):
        do_run(FakeAlive((200, run_body(content=content))))


# --- Pannes passagères : réessayées pour les runs ---------------------------


def test_failed_run_502_is_retried_then_succeeds() -> None:
    """Un 502 (run en échec, non facturé) est relancé après une pause."""
    pauses: list[float] = []
    fake = FakeAlive((502, {"detail": "run failed"}), (200, run_body()))
    result = do_run(fake, pauses)
    assert result.content == "Bonjour"
    assert len(fake.requests) == 2
    assert pauses == [RETRY_DELAYS_S[0]]


def test_network_timeouts_give_up_after_three_attempts() -> None:
    pauses: list[float] = []
    fake = FakeAlive(*(httpx.ReadTimeout("lent") for _ in range(3)))
    with pytest.raises(AliveError, match="ReadTimeout"):
        do_run(fake, pauses)
    assert len(fake.requests) == 3
    assert pauses == list(RETRY_DELAYS_S)


def test_rate_limit_429_is_retried() -> None:
    fake = FakeAlive((429, {"detail": "slow down"}), (200, run_body()))
    assert do_run(fake).content == "Bonjour"
    assert len(fake.requests) == 2


def test_bad_token_is_not_retried_and_never_leaked() -> None:
    """Un 401 ne passera pas au 2e essai. Le message d'erreur donne la cause
    renvoyée par Alive, mais jamais le jeton."""
    fake = FakeAlive((401, {"detail": "Token verification failed: Not enough segments"}))
    with pytest.raises(AliveError, match="401") as caught:
        do_run(fake)
    assert "Not enough segments" in str(caught.value)
    assert TOKEN not in str(caught.value)
    assert len(fake.requests) == 1


# --- Mise en place de l'environnement de mesure -----------------------------


def test_create_workspace_turns_agent_evolution_off() -> None:
    fake = FakeAlive((200, {"id": "ws-1", **{flag: False for flag in EVOLUTION_FLAGS}}))

    async def go():
        async with make_client(fake) as alive:
            return await alive.create_workspace("drift-campaign")

    assert asyncio.run(go()) == "ws-1"
    assert fake.body(0) == {"name": "drift-campaign", **{flag: False for flag in EVOLUTION_FLAGS}}


def test_create_workspace_fails_if_alive_keeps_evolution_on() -> None:
    reply = {"id": "ws-1", **{flag: False for flag in EVOLUTION_FLAGS}}
    reply["reflection_learnings_enabled"] = True
    fake = FakeAlive((200, reply))

    async def go():
        async with make_client(fake) as alive:
            await alive.create_workspace("drift-campaign")

    with pytest.raises(AliveError, match="reflection_learnings_enabled"):
        asyncio.run(go())


def _deployment_echo(**changes: object) -> dict:
    """Réponse d'Alive à un PATCH de déploiement (forme observée le 01/10)."""
    echo = {
        "id": "dp-1",
        "model": MODEL,
        "reasoning_effort": "none",
        "run_defaults": {
            "context": {"room": False, "notice": False, "aliveness": False},
            "conversation": "messages",
            "model_fallback": False,
            "platform_tools": False,
            "system_prompt": "You are a helpful assistant.",
        },
    }
    echo.update(changes)
    return echo


def _create_deployment(fake: FakeAlive) -> str:
    async def go():
        async with make_client(fake) as alive:
            return await alive.create_deployment(
                "th-1", "ag-1", model=MODEL, system_prompt="You are a helpful assistant."
            )

    return asyncio.run(go())


def test_create_deployment_sends_the_recipe_then_sets_reasoning() -> None:
    fake = FakeAlive((200, {"id": "dp-1"}), (200, _deployment_echo()))
    assert _create_deployment(fake) == "dp-1"

    created = fake.body(0)
    assert created["agent_id"] == "ag-1"
    assert created["model"] == MODEL
    assert created["system_prompt"] == "You are a helpful assistant."
    for field, value in DEPLOYMENT_RECIPE.items():
        assert created[field] == value
    assert created["model_fallback"] is False

    patch = fake.requests[1]
    assert patch.method == "PATCH"
    assert patch.url.path == "/api/v1/threads/th-1/deployments/dp-1"
    assert fake.body(1) == {"reasoning_effort": "none"}


@pytest.mark.parametrize(
    "echo",
    [
        _deployment_echo(reasoning_effort="high"),
        _deployment_echo(model="google/gemini-3.1-flash-lite"),
        _deployment_echo(run_defaults={"model_fallback": True, "system_prompt": "You are a helpful assistant."}),
        _deployment_echo(run_defaults={"model_fallback": False, "system_prompt": "autre"}),
    ],
    ids=["effort", "modèle", "fallback", "system_prompt"],
)
def test_create_deployment_checks_what_alive_actually_stored(echo: dict) -> None:
    fake = FakeAlive((200, {"id": "dp-1"}), (200, echo))
    with pytest.raises(AliveError, match="mal réglé"):
        _create_deployment(fake)


def test_unknown_model_is_reported_and_creation_not_retried() -> None:
    """Un id absent du catalogue est refusé dès la création (observé le 01/10).
    Les créations ne sont jamais réessayées : risque de doublon."""
    fake = FakeAlive((400, {"detail": "Unknown model: 'openai/nope'"}))
    with pytest.raises(AliveError, match="Unknown model"):
        _create_deployment(fake)
    assert len(fake.requests) == 1


def test_creation_502_is_not_retried() -> None:
    fake = FakeAlive((502, {"detail": "boom"}), (200, {"id": "dp-1"}))
    with pytest.raises(AliveError, match="502"):
        _create_deployment(fake)
    assert len(fake.requests) == 1


# --- Jeton ------------------------------------------------------------------


def test_from_env_requires_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALIVE_TOKEN", raising=False)
    with pytest.raises(AliveError, match="ALIVE_TOKEN"):
        AliveClient.from_env()


def test_from_env_uses_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALIVE_TOKEN", f"  {TOKEN}\n")
    fake = FakeAlive((200, run_body()))

    async def go():
        async with AliveClient.from_env(transport=httpx.MockTransport(fake)) as alive:
            await alive.run(ROOM, DEPLOYMENT, "Say OK", expected_model=MODEL)

    asyncio.run(go())
    assert fake.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"
