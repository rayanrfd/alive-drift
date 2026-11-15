"""Tests de mab/tools.py : les fonctions FHIR comme outils, sans réseau ni serveur."""

import hashlib
import json

import pytest

from alive_drift.mab.actions import GET, parse_reply, reply_after_get, reply_after_get_error
from alive_drift.mab.fhir import ServerUnreachable
from alive_drift.mab.tasks import FHIR_API_BASE, load_funcs, load_tasks
from alive_drift.mab.tools import (TOOLS_PROMPT_TEMPLATE, call_tool, first_message_tools, get_url,
                                   history_from_calls, tool_specs)

SPECS = {s.name: s for s in tool_specs(load_funcs())}


def never(url, api_base):
    raise AssertionError("aucun GET ne doit partir")


def extract_posts(history):
    """Copie de extract_posts de refsol.py (MedAgentBench), sur des dicts au lieu d'objets."""
    posts = []
    for idx, i in enumerate(history):
        if i["role"] == "agent" and "POST" in i["content"]:
            if idx < len(history) and "POST request accepted" in history[idx + 1]["content"]:
                r = i["content"]
                posts.append((r.split("\n")[0][4:].strip(), json.loads("\n".join(r.split("\n")[1:]))))
    return posts


def test_les_neuf_outils():
    assert list(SPECS) == ["Condition_Search_Problems", "Observation_Search_Labs", "Observation_Search_Vitals",
                           "Observation_Create_Vitals", "MedicationRequest_Search_Signed", "MedicationRequest_Create",
                           "Procedure_Search_Orders", "ServiceRequest_Create", "Patient_Search"]
    assert [(s.method, s.resource) for s in SPECS.values()][:4] == [
        ("GET", "Condition"), ("GET", "Observation"), ("GET", "Observation"), ("POST", "Observation")]
    funcs = load_funcs()
    assert all(s.schema == f["parameters"] and s.description == f["description"] for s, f in zip(SPECS.values(), funcs))


def test_le_gabarit_ne_bouge_pas_et_le_message():
    assert hashlib.sha256(TOOLS_PROMPT_TEMPLATE.encode()).hexdigest()[:12] == "5a2bf1b8235f"
    task = load_tasks()[0]
    message = first_message_tools(task)
    assert message.endswith(f"Context: {task.context}\nQuestion: {task.instruction}")
    assert "FINISH([answer1, answer2, ...])" in message and "GET url" not in message


def test_get_meme_adresse_et_meme_texte_que_medagentbench():
    spec = SPECS["Observation_Search_Labs"]
    url = get_url(spec, {"patient": "S6534835", "code": "A1C", "date": None})
    assert url == f"{FHIR_API_BASE}Observation?patient=S6534835&code=A1C&_format=json"
    # l'adresse que l'agent aurait écrite donne la même chose avec le parseur d'origine
    written = parse_reply(f"GET {FHIR_API_BASE}Observation?patient=S6534835&code=A1C")
    assert written.kind == GET and written.url == url
    seen = []
    reply, record = call_tool(spec, {"patient": "S6534835", "code": "A1C"},
                              get=lambda u, b: seen.append(u) or {"status_code": 200, "data": '{"total": 1}'})
    assert seen == [url] and reply == reply_after_get('{"total": 1}')
    assert record == {"tool": "Observation_Search_Labs", "arguments": {"patient": "S6534835", "code": "A1C"},
                      "kind": "get", "url": url, "reply": reply}


def test_get_en_erreur_et_serveur_injoignable():
    spec = SPECS["Patient_Search"]
    reply, record = call_tool(spec, {"family": "x"}, get=lambda u, b: {"error": "404 Client Error"})
    assert reply == reply_after_get_error("404 Client Error") and record["error"] == "404 Client Error"

    def down(url, api_base):
        raise ServerUnreachable("serveur FHIR injoignable")
    _, record = call_tool(spec, {"family": "x"}, get=down)
    assert record["unreachable"] is True                     # panne de notre côté : la tâche sera relancée


def test_post_enregistre_jamais_envoye():
    spec = SPECS["ServiceRequest_Create"]
    payload = {"resourceType": "ServiceRequest", "subject": {"reference": "Patient/S1"}}
    reply, record = call_tool(spec, payload, get=never)
    assert reply.startswith("POST request accepted and executed successfully.")
    assert (record["kind"], record["url"], record["arguments"]) == ("post", f"{FHIR_API_BASE}ServiceRequest", payload)


def test_arguments_pas_un_objet():
    reply, record = call_tool(SPECS["Patient_Search"], ["x"], get=never)
    assert record["kind"] == "invalid" and "JSON object" in reply


def test_historique_lu_par_refsol():
    get_spec, post_spec = SPECS["Patient_Search"], SPECS["MedicationRequest_Create"]
    payload = {"resourceType": "MedicationRequest", "status": "active"}
    calls = [call_tool(get_spec, {"identifier": "S1"}, get=lambda u, b: {"status_code": 200, "data": "{}"})[1],
             call_tool(post_spec, payload, get=never)[1],
             call_tool(get_spec, "x", get=never)[1]]
    history = history_from_calls("message", calls, 'FINISH(["S1"])')
    assert [h["role"] for h in history] == ["user", "agent", "user", "agent", "user", "agent", "user", "agent"]
    assert history[1]["content"] == f"GET {FHIR_API_BASE}Patient?identifier=S1"
    assert extract_posts(history) == [(f"{FHIR_API_BASE}MedicationRequest", payload)]
    assert history[-1]["content"] == 'FINISH(["S1"])'


def test_noms_en_double_refuses():
    funcs = load_funcs()
    with pytest.raises(ValueError, match="même nom"):
        tool_specs([funcs[0], funcs[0]])
    with pytest.raises(ValueError, match="inattendue"):
        tool_specs([{**funcs[0], "name": "PUT {api_base}/Condition"}])
