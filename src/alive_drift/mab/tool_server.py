"""Le serveur MCP de MedAgentBench : les 9 fonctions FHIR comme outils, appelés par l'agent depuis Alive (morceau 40).

Alive est dans le cloud, ce serveur tourne sur le Mac à côté du serveur FHIR (Docker) : un
tunnel (cloudflared) lui donne une adresse publique. L'adresse complète contient un chemin
secret (fichier --secret-file, créé une fois puis réutilisé) : seul Alive, qui la connaît,
peut appeler le serveur. Le chemin secret n'est jamais affiché (journal d'accès coupé).

Chaque connecteur déclaré chez Alive pointe vers ce serveur avec un paramètre « w » différent
(…/mcp?w=1, ?w=2…), un par worker : Alive n'envoie aucun identifiant de run (sonde du 15/11),
c'est ce paramètre, avec l'heure, qui rattache un appel à sa tâche (tool_loop, morceau 41).

Chaque appel est écrit dans --log (une ligne JSON) : heure, worker, outil, arguments, adresse,
texte renvoyé à l'agent (voir tools.call_tool). Alive garde la liste des outils en mémoire
depuis la déclaration du connecteur : relancer le serveur avec d'autres outils demande de
redéclarer les connecteurs.

    uv run --with "mcp<2" python -m alive_drift.mab.tool_server --log outputs/mab/tool_calls.jsonl

Nécessite le paquet mcp en version 1 (pas dans les dépendances du dépôt : --with "mcp<2").
"""

import argparse
import contextlib
import json
import secrets
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Route

from alive_drift.mab.fhir import fhir_get
from alive_drift.mab.tasks import FHIR_API_BASE, FUNCS_PATH, load_funcs
from alive_drift.mab.tools import SECRET_FILE, ToolSpec, call_tool, tool_specs


def now_ms() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_or_create_secret(path) -> str:
    """Le chemin secret : relu s'il existe (les connecteurs restent valides), sinon créé (droits 600)."""
    path = Path(path)
    if path.exists():
        secret = path.read_text(encoding="utf-8").strip()
        if len(secret) < 16:
            raise ValueError(f"{path} : chemin secret trop court")
        return secret
    path.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_urlsafe(24)
    with open(path, "x", encoding="utf-8") as f:
        f.write(secret)
    path.chmod(0o600)
    return secret


def build_app(specs: list[ToolSpec], log_path, secret: str, api_base: str = FHIR_API_BASE,
              get: Callable[..., dict] = fhir_get, clock: Callable[[], str] = now_ms) -> Starlette:
    """L'application ASGI : POST /<secret>/mcp, protocole MCP « streamable HTTP », sans session."""
    by_name = {s.name: s for s in specs}
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    server = Server("medagentbench-fhir")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name=s.name, description=s.description, inputSchema=s.schema) for s in specs]

    async def handle_call(name: str, arguments: dict) -> list[types.TextContent]:
        request = server.request_context.request
        worker = request.query_params.get("w") if request is not None else None
        at = clock()
        spec = by_name.get(name)
        if spec is None:
            reply, record = f"Unknown tool: {name}", {"tool": name, "kind": "invalid", "arguments": arguments,
                                                       "url": None, "reply": f"Unknown tool: {name}"}
        else:
            reply, record = await anyio.to_thread.run_sync(lambda: call_tool(spec, arguments, api_base, get))
        with lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": at, "worker": worker, **record}, ensure_ascii=False) + "\n")
        return [types.TextContent(type="text", text=reply)]

    try:  # MedAgentBench ne validait pas les arguments : on ne le fait pas non plus
        server.call_tool(validate_input=False)(handle_call)
    except TypeError:
        server.call_tool()(handle_call)

    options = {"app": server, "stateless": True}
    try:
        from mcp.server.transport_security import TransportSecuritySettings
        options["security_settings"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        manager = StreamableHTTPSessionManager(**options)
    except (ImportError, TypeError):
        options.pop("security_settings", None)
        manager = StreamableHTTPSessionManager(**options)

    class Endpoint:  # une instance (pas une fonction) : Starlette la traite comme une app ASGI
        async def __call__(self, scope, receive, send):
            await manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            yield

    return Starlette(routes=[Route(f"/{secret}/mcp", endpoint=Endpoint(), methods=["GET", "POST", "DELETE"])],
                     lifespan=lifespan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serveur MCP : les fonctions FHIR de MedAgentBench comme outils.")
    parser.add_argument("--log", required=True, help="journal des appels (JSONL, complété, jamais écrasé)")
    parser.add_argument("--secret-file", default=SECRET_FILE)
    parser.add_argument("--funcs", default=FUNCS_PATH)
    parser.add_argument("--api-base", default=FHIR_API_BASE)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        specs = tool_specs(load_funcs(args.funcs))
        secret = read_or_create_secret(args.secret_file)
    except (ValueError, OSError) as err:
        print(f"REFUS : {err}", file=sys.stderr)
        return 2
    import uvicorn
    print(f"{len(specs)} outils : {', '.join(s.name for s in specs)}")
    print(f"serveur sur 127.0.0.1:{args.port}, chemin secret dans {args.secret_file}, journal {args.log}")
    uvicorn.run(build_app(specs, args.log, secret, args.api_base), host="127.0.0.1", port=args.port,
                access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
