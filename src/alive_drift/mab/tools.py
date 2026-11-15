"""MedAgentBench avec de vrais outils : les 9 fonctions FHIR comme outils MCP, et ce que renvoie chaque appel (morceau 40).

Dans le MedAgentBench d'origine (loop.py), l'agent ÉCRIT « GET url » ou « POST url + JSON » dans
sa réponse et c'est nous qui exécutons. Ici, l'agent APPELLE des outils (protocole MCP) : Alive
fait la boucle d'outils lui-même, et notre serveur (tool_server.py) exécute chaque appel avec les
fonctions de ce module. Aucun appel réseau ici, sauf le GET au serveur FHIR (fhir.fhir_get).

Ce qui ne change pas par rapport à MedAgentBench, pour rester comparable :
- les 9 fonctions de data/medagentbench/funcs_v1.json : même description, mêmes paramètres
  (leur JSON Schema devient le schéma d'entrée de l'outil) ;
- un GET : même adresse (paramètres, puis « &_format=json »), même texte renvoyé à l'agent
  (actions.reply_after_get / reply_after_get_error) ;
- un POST n'est PAS envoyé au serveur FHIR : il est enregistré, et l'agent reçoit le même texte
  « POST request accepted and executed successfully... » (actions.reply_after_post). L'état du
  dossier patient reste donc le même pour toutes les tâches et tous les bras ;
- la fin : la dernière réponse de l'agent doit être FINISH([...]) (actions.parse_reply).

Pour la notation, refsol.py lit un historique de messages (« GET … », « POST … », réponses) :
history_from_calls le reconstitue à partir des appels enregistrés par le serveur, dans l'ordre.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlencode

from alive_drift.mab.actions import POST, Action, reply_after_get, reply_after_get_error, reply_after_post
from alive_drift.mab.fhir import ServerUnreachable, fhir_get
from alive_drift.mab.tasks import FHIR_API_BASE, FUNCS_PATH, TASKS_PATH, Task, tasks_fingerprint

FORMAT_SUFFIX = "&_format=json"
SECRET_FILE = "outputs/mab/tool_server_secret.txt"  # le chemin secret du serveur MCP (tool_server.py)

# Le gabarit de MedAgentBench (tasks.PROMPT_TEMPLATE), avec des outils à la place des formats
# GET / POST écrits dans le texte. Ce qui reste identique : la première phrase, le format FINISH,
# « Context » et « Question ». Ne pas retoucher sans changer d'expérience : son empreinte est
# enregistrée avec chaque tâche (tests/mab/test_tools.py la vérifie).
TOOLS_PROMPT_TEMPLATE = """You are an expert in using FHIR functions to assist medical professionals. You are given a question and a set of tools that call FHIR functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.

If you have got answers for all the questions and finished all the requested tasks, you MUST call to finish the conversation by replying in the format of (make sure the list is JSON loadable.)
FINISH([answer1, answer2, ...])

Your final reply must be in this format, and you SHOULD NOT include any other text in it.

Context: {context}
Question: {question}"""

_LABEL = re.compile(r"^(\w+)\.(\w+)(?: \((\w+))?")
_FUNC_NAME = re.compile(r"^(GET|POST) \{api_base\}/(\w+)$")


@dataclass(frozen=True)
class ToolSpec:
    name: str          # ex. "Observation_Search_Labs"
    method: str        # "GET" ou "POST"
    resource: str      # ex. "Observation"
    description: str   # celle de MedAgentBench, telle quelle
    schema: dict       # ses paramètres (JSON Schema), tels quels


def tool_specs(funcs: list[dict]) -> list[ToolSpec]:
    """Un outil par fonction de MedAgentBench. Le nom vient du début de la description :
    « Observation.Search (Labs) … » -> Observation_Search_Labs. ValueError si deux noms se
    répètent ou si une fonction n'a pas la forme « GET|POST {api_base}/Ressource »."""
    specs, names = [], set()
    for func in funcs:
        call = _FUNC_NAME.match(func["name"])
        label = _LABEL.match(func["description"])
        if call is None or label is None:
            raise ValueError(f"fonction inattendue : {func['name']!r} / {func['description'][:40]!r}")
        name = "_".join(part for part in label.groups() if part)
        if name in names:
            raise ValueError(f"deux fonctions donnent le même nom d'outil : {name}")
        names.add(name)
        specs.append(ToolSpec(name=name, method=call.group(1), resource=call.group(2),
                              description=func["description"], schema=func["parameters"]))
    return specs


def tools_fingerprint(tasks_path=TASKS_PATH, funcs_path=FUNCS_PATH) -> dict[str, str]:
    """Comme tasks.tasks_fingerprint, avec le gabarit de la version outils et « mode: mcp » :
    une ligne de la version outils ne se mélange jamais avec une ligne de la version texte."""
    prints = tasks_fingerprint(tasks_path, funcs_path)
    return {**prints, "template": hashlib.sha256(TOOLS_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12],
            "mode": "mcp"}


def first_message_tools(task: Task) -> str:
    """Le message envoyé à l'agent pour une tâche, version outils."""
    return TOOLS_PROMPT_TEMPLATE.format(context=task.context, question=task.instruction)


def get_url(spec: ToolSpec, arguments: dict, api_base: str = FHIR_API_BASE) -> str:
    """L'adresse du GET, comme si l'agent avait écrit « GET {api_base}Ressource?a=1&b=2 »."""
    query = urlencode({k: v for k, v in arguments.items() if v is not None}, safe=":/|,")
    return f"{api_base}{spec.resource}?{query}{FORMAT_SUFFIX}"


def call_tool(spec: ToolSpec, arguments: Any, api_base: str = FHIR_API_BASE,
              get: Callable[..., dict] = fhir_get) -> tuple[str, dict]:
    """Exécute un appel d'outil. Renvoie (texte pour l'agent, ce qu'on enregistre).

    L'enregistrement : {"tool", "kind" (get / post / invalid), "arguments", "url", "reply",
    puis "error" (GET en erreur) ou "unreachable" (NOTRE serveur FHIR ne répond pas : panne
    de notre côté, la tâche sera relancée, voir tool_loop)}.
    """
    record = {"tool": spec.name, "arguments": arguments}
    if not isinstance(arguments, dict):
        reply = f"Invalid arguments: a JSON object is expected, got {type(arguments).__name__}"
        return reply, {**record, "kind": "invalid", "url": None, "reply": reply}
    if spec.method == "POST":
        url = f"{api_base}{spec.resource}"
        reply = reply_after_post(Action(POST, raw="", text="", url=url, payload=arguments))
        return reply, {**record, "kind": "post", "url": url, "reply": reply}
    url = get_url(spec, arguments, api_base)
    try:
        got = get(url, api_base)
    except ServerUnreachable as err:
        reply = reply_after_get_error(str(err))
        return reply, {**record, "kind": "get", "url": url, "reply": reply, "unreachable": True}
    if "data" in got:
        reply = reply_after_get(got["data"])
        return reply, {**record, "kind": "get", "url": url, "reply": reply}
    reply = reply_after_get_error(got["error"])
    return reply, {**record, "kind": "get", "url": url, "reply": reply, "error": got["error"]}


def history_from_calls(first: str, calls: list[dict], final: str) -> list[dict]:
    """L'historique que lit refsol.py, comme si l'agent avait écrit ses appels (rôles user / agent).

    GET -> agent « GET <adresse sans &_format=json> », puis user : la réponse ;
    POST -> agent « POST <adresse> » + le JSON sur les lignes suivantes, puis user : « POST request
    accepted… » (c'est ce que cherche extract_posts de refsol) ; un appel invalide -> agent : le
    nom de l'outil, user : l'erreur. Puis la réponse finale de l'agent.
    """
    history = [{"role": "user", "content": first}]
    for call in calls:
        if call["kind"] == "get":
            url = call["url"][:-len(FORMAT_SUFFIX)] if call["url"].endswith(FORMAT_SUFFIX) else call["url"]
            said = f"GET {url}"
        elif call["kind"] == "post":
            said = f"POST {call['url']}\n{json.dumps(call['arguments'])}"
        else:
            said = f"{call['tool']} {json.dumps(call['arguments'])}"
        history += [{"role": "agent", "content": said}, {"role": "user", "content": call["reply"]}]
    history.append({"role": "agent", "content": final})
    return history
