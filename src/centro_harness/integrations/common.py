"""Piezas comunes: cómo se le cuenta al framework lo que decidió la puerta."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from centro_harness.hitl import GateOutcome, ToolRegistry, ToolSpec


def describe_outcome(outcome: GateOutcome, registry: ToolRegistry) -> str:
    """Texto que ve el modelo tras llamar a una herramienta por la puerta."""
    rec = outcome.record
    if outcome.status == "pending_approval":
        return (
            "PENDIENTE DE APROBACIÓN HUMANA: la acción NO se ejecutó. "
            f"request_id={outcome.request_id}. No la repitas; informá que espera revisión."
        )
    assert rec is not None
    if outcome.status == "completed":
        return rec.result or ""
    if outcome.status == "failed":
        return f"ERROR de la herramienta: {rec.error}"
    if rec.decision == "denied_unknown_tool":
        names = ", ".join(spec.name for spec in registry.specs())
        return f"BLOQUEADO: la herramienta no existe. Disponibles: {names}"
    return f"BLOQUEADO ({rec.decision}): la acción no se ejecutó"


def unwrap_cause(exc: BaseException, *types: type[BaseException]) -> BaseException | None:
    """Busca en la cadena de causas un error de los tipos dados (BeeAI envuelve los errores del
    modelo en `ChatModelError`: así el presupuesto agotado o la falla de infraestructura del
    harness siguen distinguiéndose de un error del modelo)."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, types):
            return cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


class GateInput(BaseModel):
    """Entrada genérica de las herramientas con puerta. Acepta los argumentos planos
    (`{"destino": ..., "texto": ...}`, lo que los modelos suelen escribir) o anidados
    (`{"arguments": {...}}`); ambos llegan a la puerta como un solo diccionario. Sin esto, los
    argumentos planos se descartaban en silencio y la herramienta corría con `{}`."""

    arguments: dict[str, Any] = Field(default_factory=dict, description="Argumentos")

    @model_validator(mode="before")
    @classmethod
    def _wrap_flat(cls, data: Any) -> Any:
        if isinstance(data, dict) and not (
            set(data) <= {"arguments"}
            and ("arguments" not in data or isinstance(data["arguments"], dict))
        ):
            return {"arguments": data}
        return data


def tool_description(spec: ToolSpec) -> str:
    """Descripción que ven los frameworks: la de la herramienta y, si se declararon, sus argumentos
    (los esquemas de entrada son genéricos, así que los nombres viajan en el texto)."""
    base = spec.description or f"Herramienta {spec.name}"
    args = spec.arguments_text()
    return f"{base}. Argumentos: {args}" if args else base
