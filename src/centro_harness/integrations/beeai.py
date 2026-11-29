"""BeeAI: herramientas que pasan por la puerta HITL.

`gated_tools(gate, thread_id)` devuelve una `Tool` de BeeAI por cada herramienta del registro.
Cualquier agente de BeeAI que las use obtiene la política del harness: riesgo bajo se ejecuta y
se audita; riesgo alto queda PENDIENTE hasta que una persona llame a `gate.resume(...)`.

`HarnessBeeChatModel(llm)` es un `ChatModel` de BeeAI que delega en un LLM del harness: con un
`TracedLLM`, el presupuesto (llamadas/tokens/segundos) y las trazas alcanzan también al agente.
Se usa con `ReActAgent` (formato de texto: `Function Name:` / `Function Input:`), sin llamadas
nativas a herramientas.

Límite: el esquema de entrada es genérico (`arguments: dict`), porque `ToolSpec` no declara los
argumentos de cada herramienta. Un modelo débil puede confundirse con eso.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from centro_harness.hitl import HITLGate
from centro_harness.integrations.common import GateInput, describe_outcome, tool_description

try:
    from beeai_framework.backend import AssistantMessage, ChatModel, ChatModelOutput
    from beeai_framework.backend.types import ChatModelInput
    from beeai_framework.context import RunContext
    from beeai_framework.emitter import Emitter
    from beeai_framework.tools import StringToolOutput, Tool, ToolRunOptions
except ImportError as exc:  # pragma: no cover - depende del extra
    raise ImportError("Falta BeeAI: pip install -e '.[beeai]'") from exc


class GatedBeeTool(Tool[GateInput, ToolRunOptions, StringToolOutput]):
    name = "gated"  # se reemplaza por instancia; la clase base exige que existan
    description = "Herramienta con supervisión humana"

    def __init__(self, gate: HITLGate, tool_name: str, thread_id: str) -> None:
        super().__init__()
        self._gate = gate
        self._thread_id = thread_id
        self.name = tool_name
        spec = gate.registry.spec(tool_name)
        self.description = tool_description(spec) if spec else f"Herramienta {tool_name}"

    @property
    def input_schema(self) -> type[GateInput]:
        return GateInput

    def _create_emitter(self) -> Emitter:
        return Emitter.root().child(namespace=["tool", "gated", self.name], creator=self)

    async def _run(
        self, input: GateInput, options: ToolRunOptions | None, context: RunContext
    ) -> StringToolOutput:
        outcome = self._gate.submit(self.name, input.arguments, thread_id=self._thread_id)
        return StringToolOutput(describe_outcome(outcome, self._gate.registry))


def gated_tools(gate: HITLGate, *, thread_id: str) -> list[GatedBeeTool]:
    return [GatedBeeTool(gate, spec.name, thread_id) for spec in gate.registry.specs()]


def _flatten(messages: list[Any]) -> str:
    parts = []
    for msg in messages:
        role = getattr(msg, "role", "?")
        text = msg.text if hasattr(msg, "text") else str(msg)
        parts.append(f"[{role}]\n{text}")
    return "\n\n".join(parts)


def _cut_at_stop(text: str, stops: list[str] | None) -> str:
    """Corta en la primera secuencia de parada: si el modelo sigue, inventa el resultado de la
    herramienta y la herramienta nunca se llama (visto con CrewAI y modelos reales)."""
    cuts = [text.find(stop) for stop in (stops or []) if stop and text.find(stop) != -1]
    return text[: min(cuts)].rstrip() if cuts else text


_PREFIXES = ("Thought:", "Function Name:", "Final Answer:")


def _ensure_thought(text: str) -> str:
    """BeeAI exige que la salida empiece con `Thought:`; si empieza con otra cosa toma TODO como
    respuesta final y la herramienta nunca se llama. Visto con un modelo real: copió la palabra
    "Instruction:" del prompt de BeeAI y siguió con `Function Name:` / `Function Input:`. Si hay un
    paso de herramienta (o una respuesta final) sin `Thought:` antes, lo que haya antes pasa a ser
    el `Thought:`. El texto sin ninguna instrucción conocida no se toca."""
    lines = text.strip().splitlines()
    if not lines or lines[0].lstrip().startswith("Thought:"):
        return text
    first = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith(_PREFIXES)), None)
    if first is None:
        return text
    before = " ".join(ln.strip() for ln in lines[:first] if ln.strip())
    before = before.removeprefix("Instruction:").strip()[:200] or "Continúo con el pedido."
    return "\n".join([f"Thought: {before}", *lines[first:]])


class HarnessBeeChatModel(ChatModel):
    """Adaptador: BeeAI llama al modelo, el harness responde con su LLM (con presupuesto)."""

    tool_choice_support = {"none", "auto"}  # type: ignore[assignment]

    def __init__(self, llm: Any, model: str = "harness") -> None:
        super().__init__(model_supports_tool_calling=False)
        self._harness_llm = llm
        self._model = model

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider_id(self) -> Any:
        return "harness"

    def _answer(self, input: ChatModelInput) -> ChatModelOutput:
        stops = list(input.stop_sequences or []) + ["\nFunction Output:"]
        text = self._harness_llm.generate(_flatten(input.messages), label="beeai")
        return ChatModelOutput(
            output=[AssistantMessage(_ensure_thought(_cut_at_stop(text, stops)))]
        )

    async def _create(self, input: ChatModelInput, run: RunContext) -> ChatModelOutput:
        return self._answer(input)

    async def _create_stream(
        self, input: ChatModelInput, run: RunContext
    ) -> AsyncGenerator[ChatModelOutput]:
        yield self._answer(input)
