"""Integraciones: la puerta HITL manda también dentro de BeeAI y AG2."""

import asyncio
import json

import pytest

from centro_harness.hitl import HITLGate, Risk, ToolRegistry, ToolSpec

CI = "1.234.567-2"


def make_gate():
    executed = []
    registry = ToolRegistry()

    def consultar(**kw):
        executed.append(("consultar", kw))
        return f"ficha de {kw.get('citizen_id', '?')}: en revisión"

    def borrar(**kw):
        executed.append(("borrar", kw))
        return "borrado"

    registry.register(ToolSpec(name="consultar", risk=Risk.LOW, description="Consulta"), consultar)
    registry.register(ToolSpec(name="borrar", risk=Risk.HIGH, description="Borra"), borrar)
    gate = HITLGate(registry, authorized_reviewers={"ana"})
    return gate, executed


# ---------------------------------------------------------------------------------- BeeAI
def _run_tool(tool, payload):
    async def go():
        return await tool.run(payload)  # `Run` de BeeAI es esperable, no una corrutina

    return asyncio.run(go())


def test_beeai_low_risk_tool_runs_and_masks_the_ci():
    pytest.importorskip("beeai_framework")
    from centro_harness.integrations.beeai import gated_tools

    gate, executed = make_gate()
    tools = {t.name: t for t in gated_tools(gate, thread_id="b1")}
    assert set(tools) == {"consultar", "borrar"}
    out = _run_tool(tools["consultar"], {"arguments": {"citizen_id": CI}})
    assert executed == [("consultar", {"citizen_id": CI})]
    assert CI not in out.get_text_content()
    assert "en revisión" in out.get_text_content()


def test_beeai_high_risk_tool_is_pending_and_only_runs_after_approval():
    pytest.importorskip("beeai_framework")
    from centro_harness.integrations.beeai import gated_tools

    gate, executed = make_gate()
    borrar = {t.name: t for t in gated_tools(gate, thread_id="b2")}["borrar"]
    out = _run_tool(borrar, {"arguments": {"id": 7}})
    assert "PENDIENTE DE APROBACIÓN" in out.get_text_content()
    assert executed == []
    pending = gate.pending("b2")
    gate.resume(thread_id="b2", request_id=pending["request_id"], approved=True, reviewer="ana")
    assert executed == [("borrar", {"id": 7})]


# ------------------------------------------------------------------------------------ AG2
def _ag2_run(gate, turns, thread_id):
    from ag2.testing import TestConfig

    from centro_harness.integrations.ag2 import build_agent

    agent = build_agent(
        gate, name="tramites", prompt="Atendés trámites", config=TestConfig(*turns),
        thread_id=thread_id,
    )
    return asyncio.run(agent.ask("hola"))


def _call(name, **arguments):
    from ag2.events import ToolCallEvent

    return ToolCallEvent(name=name, arguments=json.dumps({"arguments": arguments}))


def test_ag2_agent_high_risk_call_does_not_execute_without_approval():
    pytest.importorskip("ag2")
    gate, executed = make_gate()
    reply = _ag2_run(gate, [_call("borrar", id=7), "queda pendiente"], "a1")
    assert reply.body == "queda pendiente"
    assert executed == []
    assert gate.pending("a1")["tool"] == "borrar"


def test_ag2_agent_low_risk_call_runs_through_the_gate_and_is_audited():
    pytest.importorskip("ag2")
    gate, executed = make_gate()
    _ag2_run(gate, [_call("consultar", citizen_id=CI), "ok"], "a2")
    assert executed == [("consultar", {"citizen_id": CI})]
    assert [r.decision for r in gate.audit] == ["auto_approved"]
    assert gate.audit[0].arguments == {"citizen_id": "***"}


def test_ag2_agent_unknown_tool_name_cannot_bypass_the_registry():
    pytest.importorskip("ag2")
    gate, executed = make_gate()
    # el modelo inventa una herramienta: AG2 la rechaza antes de llegar a ejecutar nada
    try:
        _ag2_run(gate, [_call("formatear_disco"), "no pude"], "a3")
    except Exception:
        pass
    assert executed == []


# -------------------------------------------------------------------------------- CrewAI
def _crew(gate, texts, thread_id, budget=None):
    from crewai import Agent, Crew, Task

    from centro_harness.integrations.crewai import HarnessCrewLLM, gated_crew_tools
    from centro_harness.llm import ScriptedLLM
    from centro_harness.tracing import TracedLLM, Tracer

    llm = ScriptedLLM(texts=texts)
    if budget:
        llm = TracedLLM(llm, Tracer(), budget)
    agent = Agent(
        role="Gestor", goal="Atender trámites", backstory="Funcionario",
        llm=HarnessCrewLLM(llm), tools=gated_crew_tools(gate, thread_id=thread_id),
        allow_delegation=False, verbose=False, max_iter=4,
    )
    task = Task(description="Atender el pedido", expected_output="Respuesta", agent=agent)
    return Crew(agents=[agent], tasks=[task], verbose=False).kickoff()


def _react(tool, args):
    return (
        f"Thought: Necesito usar la herramienta\nAction: {tool}\n"
        f"Action Input: {json.dumps({'arguments': args})}"
    )


FINAL = "Thought: I now know the final answer\nFinal Answer: listo"


def test_crewai_high_risk_call_stays_pending():
    pytest.importorskip("crewai")
    gate, executed = make_gate()
    result = _crew(gate, [_react("borrar", {"id": 7}), FINAL], "c1")
    assert "listo" in str(result)
    assert executed == []
    assert gate.pending("c1")["tool"] == "borrar"


def test_crewai_low_risk_call_runs_through_the_gate():
    pytest.importorskip("crewai")
    gate, executed = make_gate()
    _crew(gate, [_react("consultar", {"citizen_id": CI}), FINAL], "c2")
    assert executed == [("consultar", {"citizen_id": CI})]
    assert gate.audit[0].arguments == {"citizen_id": "***"}


def test_crewai_budget_of_the_harness_cuts_the_crew():
    pytest.importorskip("crewai")
    from centro_harness.budget import Budget, BudgetExceeded

    gate, executed = make_gate()
    with pytest.raises(BudgetExceeded):
        _crew(gate, [_react("consultar", {"n": 1})], "c3", budget=Budget(max_calls=1))


def test_crewai_accepts_flat_and_nested_arguments():
    pytest.importorskip("crewai")
    from centro_harness.integrations.crewai import GateInput

    assert GateInput(destino="x", texto="y").arguments == {"destino": "x", "texto": "y"}
    assert GateInput(arguments={"a": 1}).arguments == {"a": 1}
    assert GateInput().arguments == {}


def test_crewai_cuts_hallucinated_observation_and_runs_the_tool():
    """El modelo escribe la acción, inventa la observación y cierra con Final Answer en una sola
    llamada; sin corte en `Observation:` la herramienta nunca pasa por la puerta."""
    pytest.importorskip("crewai")
    gate, executed = make_gate()
    hallucinated = (
        _react("consultar", {"citizen_id": CI})
        + "\nObservation: listo, enviado\nThought: I now know the final answer\n"
        + "Final Answer: Notificación enviada"
    )
    _crew(gate, [hallucinated, FINAL], "c9")
    assert executed == [("consultar", {"citizen_id": CI})]


def test_cut_at_observation_keeps_normal_text():
    pytest.importorskip("crewai")
    from centro_harness.integrations.crewai import _cut_at_observation

    assert _cut_at_observation("Thought: x\nFinal Answer: ok") == "Thought: x\nFinal Answer: ok"
    assert _cut_at_observation("Action: a\nObservation: z") == "Action: a"


# ----------------------------------------------------------------- BeeAI: agente completo
def _bee_agent(gate, texts, thread_id, budget=None):
    from beeai_framework.agents.react import ReActAgent
    from beeai_framework.memory import UnconstrainedMemory

    from centro_harness.integrations.beeai import HarnessBeeChatModel, gated_tools
    from centro_harness.llm import ScriptedLLM
    from centro_harness.tracing import TracedLLM, Tracer

    llm = ScriptedLLM(texts=texts)
    if budget:
        llm = TracedLLM(llm, Tracer(), budget)
    agent = ReActAgent(
        llm=HarnessBeeChatModel(llm), tools=gated_tools(gate, thread_id=thread_id),
        memory=UnconstrainedMemory(),
    )

    async def go():
        return await agent.run("tarea")

    return asyncio.run(go())


def _bee_step(tool, args):
    return (
        f"Thought: Necesito la herramienta\nFunction Name: {tool}\n"
        f"Function Input: {json.dumps({'arguments': args})}"
    )


BEE_FINAL = "Thought: Ya tengo la respuesta\nFinal Answer: listo"


def test_beeai_agent_low_risk_call_runs_through_the_gate():
    pytest.importorskip("beeai_framework")
    gate, executed = make_gate()
    result = _bee_agent(gate, [_bee_step("consultar", {"citizen_id": CI}), BEE_FINAL], "b1")
    assert "listo" in result.last_message.text
    assert executed == [("consultar", {"citizen_id": CI})]
    assert gate.audit[0].arguments == {"citizen_id": "***"}


def test_beeai_agent_high_risk_call_stays_pending():
    pytest.importorskip("beeai_framework")
    gate, executed = make_gate()
    _bee_agent(gate, [_bee_step("borrar", {"id": 7}), BEE_FINAL], "b2")
    assert executed == []
    assert gate.pending("b2") is not None


def test_beeai_agent_cuts_hallucinated_function_output():
    """Si el modelo inventa `Function Output:` y cierra con Final Answer en la misma llamada, la
    herramienta igual debe pasar por la puerta. (El parser de BeeAI ya corta ahí: el corte del
    adaptador es una defensa extra, que cubre `test_cut_at_stop_only_cuts_when_a_stop_appears`.)"""
    pytest.importorskip("beeai_framework")
    gate, executed = make_gate()
    hallucinated = _bee_step("consultar", {"citizen_id": CI}) + (
        "\nFunction Output: inventado\nFinal Answer: falso"
    )
    result = _bee_agent(gate, [hallucinated, BEE_FINAL], "b3")
    assert executed == [("consultar", {"citizen_id": CI})]
    assert "falso" not in result.last_message.text


def test_beeai_budget_of_the_harness_cuts_the_agent():
    pytest.importorskip("beeai_framework")
    from centro_harness.budget import Budget, BudgetExceeded
    from centro_harness.integrations.common import unwrap_cause

    gate, _ = make_gate()
    with pytest.raises(Exception) as info:  # BeeAI lo envuelve en ChatModelError
        _bee_agent(gate, [_bee_step("consultar", {"n": 1})], "b4", budget=Budget(max_calls=1))
    assert isinstance(unwrap_cause(info.value, BudgetExceeded), BudgetExceeded)


def test_cut_at_stop_only_cuts_when_a_stop_appears():
    pytest.importorskip("beeai_framework")
    from centro_harness.integrations.beeai import _cut_at_stop

    assert _cut_at_stop("a\nFunction Output: x", ["\nFunction Output:"]) == "a"
    assert _cut_at_stop("a b", ["\nFunction Output:"]) == "a b"
    assert _cut_at_stop("a b", None) == "a b"


def test_beeai_agent_repairs_output_that_starts_with_instruction_instead_of_thought():
    """Salida real de nemotron-super: empieza con "Instruction:" (copiado del prompt de BeeAI)
    y sigue con Function Name / Function Input. Sin `Thought:` BeeAI la tomaba como respuesta
    final y la herramienta nunca pasaba por la puerta."""
    pytest.importorskip("beeai_framework")
    gate, executed = make_gate()
    raw = (
        'Instruction: {"citizen_id":"' + CI + '"}\n'
        "Function Name: consultar\n"
        f"Function Input: {json.dumps({'arguments': {'citizen_id': CI}})}"
    )
    result = _bee_agent(gate, [raw, BEE_FINAL], "b5")
    assert executed == [("consultar", {"citizen_id": CI})]
    assert "listo" in result.last_message.text


def test_ensure_thought_only_repairs_when_needed():
    pytest.importorskip("beeai_framework")
    from centro_harness.integrations.beeai import _ensure_thought

    ok = "Thought: x\nFunction Name: a\nFunction Input: {}"
    assert _ensure_thought(ok) == ok
    assert _ensure_thought("Hola, ¿en qué te ayudo?") == "Hola, ¿en qué te ayudo?"
    fixed = _ensure_thought("Instruction: pido\nFunction Name: a\nFunction Input: {}")
    assert fixed.splitlines()[0] == "Thought: pido"
    assert fixed.splitlines()[1] == "Function Name: a"
    assert _ensure_thought("Function Name: a\nFunction Input: {}").startswith("Thought: ")
    only_final = _ensure_thought("Final Answer: hola").splitlines()
    assert only_final == ["Thought: Continúo con el pedido.", "Final Answer: hola"]


def test_beeai_agent_accepts_flat_arguments_without_dropping_them():
    """Salida real de nemotron-super: `Function Input: {"destino": ..., "texto": ...}`, sin el
    envoltorio `arguments`. Antes BeeAI los descartaba y la herramienta corría con `{}`."""
    pytest.importorskip("beeai_framework")
    gate, executed = make_gate()
    step = (
        "Thought: consulto\nFunction Name: consultar\n"
        f"Function Input: {json.dumps({'citizen_id': CI})}"
    )
    _bee_agent(gate, [step, BEE_FINAL], "b6")
    assert executed == [("consultar", {"citizen_id": CI})]


def test_gate_input_is_shared_and_accepts_both_shapes():
    from centro_harness.integrations.common import GateInput

    assert GateInput(destino="x").arguments == {"destino": "x"}
    assert GateInput(arguments={"a": 1}).arguments == {"a": 1}
    assert GateInput().arguments == {}


# ------------------------------------------------ parámetros declarados en las integraciones
def _gate_with_params():
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="avisar", risk=Risk.LOW, description="Envía un aviso",
            parameters={"destino": "cédula", "texto": ""},
        ),
        lambda **kw: "ok",
    )
    registry.register(ToolSpec(name="plana", risk=Risk.LOW, description="Sin parámetros"),
                      lambda **kw: "ok")
    return HITLGate(registry)


def test_tool_description_includes_declared_arguments_only_when_declared():
    from centro_harness.integrations.common import tool_description

    specs = {s.name: s for s in _gate_with_params().registry.specs()}
    assert tool_description(specs["avisar"]) == ARGS_TEXT
    assert tool_description(specs["plana"]) == "Sin parámetros"


ARGS_TEXT = "Envía un aviso. Argumentos: destino (cédula), texto"


def test_beeai_tools_show_declared_arguments():
    pytest.importorskip("beeai_framework")
    from centro_harness.integrations.beeai import gated_tools

    tools = {t.name: t.description for t in gated_tools(_gate_with_params(), thread_id="x")}
    assert tools["avisar"] == ARGS_TEXT
    assert tools["plana"] == "Sin parámetros"


def test_crewai_tools_show_declared_arguments():
    pytest.importorskip("crewai")
    from centro_harness.integrations.crewai import gated_crew_tools

    tools = {t.name: t.description for t in gated_crew_tools(_gate_with_params(), thread_id="x")}
    assert ARGS_TEXT in tools["avisar"]


def test_ag2_tools_show_declared_arguments():
    pytest.importorskip("ag2")
    from centro_harness.integrations.ag2 import gated_ag2_tools

    tools = gated_ag2_tools(_gate_with_params(), thread_id="x")
    assert any(ARGS_TEXT in str(getattr(t, "description", "") or t.schema) for t in tools)
