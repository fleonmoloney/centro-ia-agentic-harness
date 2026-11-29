# Cambios

Formato: una sección por versión, de la más nueva a la más vieja. Antes de la 1.0 la interfaz puede
cambiar entre versiones menores; lo que sí se anota siempre es cuándo cambia el **protocolo de
medición**, porque los números de un protocolo no se comparan con los de otro (ver la tabla al final).

## 0.10.0 (28/11/2026)

- **`ToolSpec.parameters`** (opcional): nombre del argumento → texto breve. Si se declara, el prompt
  del agente muestra `nombre(a, b)` y una línea por argumento, y las integraciones de BeeAI, CrewAI y
  AG2 agregan "Argumentos: ..." a la descripción de cada herramienta (sus esquemas de entrada siguen
  siendo genéricos). Sin `parameters` todo queda igual: el prompt del agente es idéntico y **el
  protocolo sigue siendo el v6**; las herramientas de la evaluación no lo usan. Tests con mutación.
- README: se corrige lo de `live-categoria-otro`, que ya estaba reformulado desde la 0.5.0 y se
  describía con el texto viejo; no se cambia el caso (pasó en las 5 corridas del v6).
- 235 pruebas.

## 0.9.3 (28/11/2026)

- Sin cambios de código (README: CI en verde en Python 3.10–3.13, conteo de pruebas y límites
  actualizados). Marca el punto en que el harness propio, AG2, CrewAI y BeeAI quedaron
  verificados con modelo real (nemotron-3.5-super, `--approve yes` y `no`): README con la tabla de
  verificación y los hallazgos de CrewAI y BeeAI.

## 0.9.2 (28/11/2026)

- **BeeAI: los argumentos planos ya no se descartan.** Con la 0.9.1 el modelo real llamó a la
  herramienta bien (pasó por la puerta, `rejected` con `--approve no`), pero la puerta mostró
  `argumentos (enmascarados): {}`: el modelo escribió `{"destino": ..., "texto": ...}` y el esquema de
  BeeAI solo aceptaba `{"arguments": {...}}`, así que los descartaba en silencio. Con `--approve yes`
  el aviso habría salido vacío. `GateInput` pasa a `integrations/common.py`, compartido por BeeAI y
  CrewAI (que ya lo aceptaba desde la 0.8.2), y acepta ambas formas. Tests con la forma real y
  mutación del validador.
- **BeeAI verificado con modelo real (super, 0.9.2):** `--approve no` no envía nada (`rejected`) y
  `--approve yes` envía el aviso con destino y texto completos (`approved`, 2 llamadas). En esa corrida
  el modelo inventó un `Function Output:`; el resultado fue correcto (no se sabe si lo cortó el
  adaptador o el parser de BeeAI).

## 0.9.1 (28/11/2026)

- **BeeAI: el adaptador repara la salida que no empieza con `Thought:`.** Con un modelo real
  (nemotron super) el agente respondió con una línea `Instruction: {...}` (palabra copiada del
  prompt de BeeAI) seguida de `Function Name:` y `Function Input:` correctos. BeeAI exige `Thought:`
  al inicio y, si falta, toma todo como respuesta final: la herramienta no se llamó
  (`Avisos []`, auditoría vacía). Ahora lo que haya antes de la primera instrucción conocida pasa a
  ser el `Thought:`. El texto sin instrucciones no se toca. Reproducido con la salida real; el test
  falla sin la reparación. Falta confirmarlo con el modelo real.

## 0.9.0 (28/11/2026)

- **BeeAI: agente completo.** `HarnessBeeChatModel(llm)` es un `ChatModel` de BeeAI que delega en un
  LLM del harness (con `TracedLLM`, el presupuesto y las trazas alcanzan al agente). Se usa con
  `ReActAgent`; las herramientas siguen pasando por la puerta HITL.
- `examples/real_model_demo.py --framework beeai`. Con un error del modelo, BeeAI lo envuelve en
  `ChatModelError`: `unwrap_cause` (en `integrations/common.py`) recupera el presupuesto agotado o la
  falla de infraestructura, para que no se confundan con un error del modelo.
- Tests: riesgo bajo ejecuta y audita, riesgo alto queda pendiente, el presupuesto corta al agente,
  el ejemplo con aprobación, y el corte en `Function Output:` (defensa extra: el parser de BeeAI ya
  corta ahí, así que ese test de integración no detecta su ausencia).
- **Sin verificar con modelo real todavía.**

## 0.8.4 (28/11/2026)

- **CrewAI: el adaptador corta la salida del modelo en `Observation:`.** Causa probable de las 4
  corridas con modelo real (super x3, ultra x1) que respondían "Notificación enviada" sin llamar a
  la herramienta: el modelo escribía la acción, inventaba la observación y cerraba con
  `Final Answer` en una sola llamada, y CrewAI tomaba esa respuesta. Reproducido con un guion que
  hace lo mismo; el test falla sin el corte. **Confirmado con el modelo real** (super): la salida cruda
  mostraba la observación inventada; con 0.8.4 la herramienta pasa por la puerta, queda pendiente y con
  `--approve yes` se envía el aviso (auditoría `approved`).

## 0.8.3 (28/11/2026)

- `examples/real_model_demo.py --show-raw` imprime la salida cruda del modelo en cada llamada. Con
  0.8.2 CrewAI siguió respondiendo sin llamar a la herramienta (super x3, ultra x1), así que
  el esquema de argumentos no era la causa; con la salida cruda se ve qué escribe el modelo.

## 0.8.2 (28/11/2026)

- CrewAI: el esquema de las herramientas (`GateInput`) mostraba `arguments` como objeto sin
  propiedades y el modelo no sabía cómo llamarlas. Ahora acepta argumentos planos
  (`{"destino": ..., "texto": ...}`, lo que el modelo escribe en `Action Input`) y anidados
  (`{"arguments": {...}}`); ambos llegan a la puerta como un solo diccionario. Falta confirmar con
  el modelo real si esto evita la respuesta sin herramienta.
- AG2 con modelo real (nemotron super) verificado con `--approve yes` (aviso enviado, auditoría
  `approved`) y `--approve no` (nada enviado, auditoría `rejected`).

## 0.8.1 (28/11/2026)

- `examples/real_model_demo.py` avisa cuando ninguna herramienta pasó por la puerta y sale con
  código 1. Con CrewAI y un modelo real, el equipo respondió "Notificación enviada" sin haber
  llamado a la herramienta (`Avisos realmente enviados: []`, auditoría vacía): no se ejecutó nada,
  pero la respuesta era falsa. Test con un modelo de guion y prueba de mutación.

## 0.8.0 (28/11/2026) · protocolo v6

- **El esquema del ticket `neutral` pasa a ser el protocolo** (ADR-017). Con "con verificador válido"
  en la descripción de `citizen_id`, `gpt-oss-120b` recalculaba mal el dígito verificador y fallaba
  4 casos de extracción con cédula válida (13/19; con `neutral`, 18/19), y super inventaba la cédula
  cuando faltaba (0/6; con `neutral`, 6/6).
- `--ticket-schema standard` queda como experimento y el reporte lo declara. Los reportes sin la
  clave (anteriores a la 0.6.4) se leen como `standard`.
- `harness-compare` trata un reporte v5 con `ticket_schema: neutral` como equivalente a un v6.
- Los números de v3 a v5 con `standard` no son comparables con los del v6.

## 0.7.3 (28/11/2026)

- README: mediciones de `openai/gpt-oss-120b` (Groq) con los esquemas `standard` y `neutral`.
  Con `standard` recalcula mal el dígito verificador de la cédula de la consulta en 4 casos que
  los otros modelos pasan; con `neutral`, 18/19. Sin cambios de código ni de protocolo.

## 0.7.2 (27/11/2026)

- `OpenAICompatLLM` envía `User-Agent: centro-ia-agentic-harness/<versión>`. Groq (por Cloudflare)
  respondía `HTTP 403 ... error code: 1010` al `Python-urllib` por defecto, así que ninguna corrida
  contra Groq funcionaba. Test con un servidor HTTP real y prueba de mutación.
- Notebook: el catálogo en vivo también manda `User-Agent`.

## 0.7.1 (27/11/2026)

- `examples/real_model_demo.py`: `--timeout` (300 s por defecto; antes eran 120 s y NVIDIA Build cortaba
  con "The read operation timed out").
- El mismo ejemplo desactiva la pregunta de CrewAI de subir la traza de la ejecución a sus
  servidores (`CREWAI_TRACING_ENABLED=false`); se reactiva exportando `true`.

## 0.7.0 (27/11/2026)

- README reescrito: mediciones con el protocolo v5 (super-120B, ultra-550B, Mistral Large 4,
  Qwen2.5-7B), el experimento `neutral` (6/6 contra 0/6 con el esquema estándar, solo en un modelo),
  lista de API pública, estado de verificación y límites al día. Lo invalidado queda dicho.
- Las mediciones de los protocolos v1 a v3 pasan a `docs/historial-mediciones.md`.
- Sin cambios de código ni de protocolo: los números de la 0.6.6 y la 0.6.7 siguen valiendo.

## 0.6.7 (27/11/2026)

- El reporte en texto declara la configuración que se aparta del protocolo estándar (variante de
  esquema, `--extra-body`, system prompt, `--timeout`, estilo de prompt). Antes un reporte pegado no
  decía si se había usado la variante `neutral`.
- Notebook: explica el código de salida 2 (error de infraestructura o violación de invariante) y 3
  (corrida cortada por cuota).

## 0.6.6 (26/11/2026)

- `harness-compare` ya no contrasta con intervalos reportes que no son comparables: casos distintos,
  protocolo distinto, variante de esquema distinta o estilo de prompt distinto. Antes un 0/6 de los
  dos casos más difíciles se comparaba con una suite de 19 casos y concluía "los intervalos no se
  solapan". Avisa cuando se mezclan protocolos.
- Notebook: desplegables de proveedor y de modelo; el catálogo en vivo excluye lo que no es de chat
  (embeddings, rerank, guardas); la clave de cada proveedor se busca en el entorno, en los Secretos
  de Colab o de Kaggle, y si no, con `getpass`.

## 0.6.5 (26/11/2026) · protocolo v5

- El esqueleto del agente deja de usar `a | null` (ADR-016): Qwen2.5-7B copiaba
  `"tool": "buscar_normativa | null"`.

## 0.6.4 (26/11/2026)

- `--ticket-schema neutral`: **experimento**, no el protocolo. Quita "con verificador válido" de la
  descripción de `citizen_id` (la validación es la misma) para separar "el modelo inventa" de "el
  prompt lo empuja a inventar". Queda en `meta.ticket_schema`.

## 0.6.3 (26/11/2026)

- `--timeout` (solo `--llm compat`): segundos de espera por respuesta. Con 120 s por defecto, Mistral
  Large 4 en NVIDIA Build cortaba 5 de 19 casos.

## 0.6.2 (26/11/2026) · protocolo v4

- Corrige el esqueleto del paso del agente (ADR-015). Con `--prompt-style example` se mostraba
  `"arguments": "<texto>"` y las dos acciones a la vez, así que un modelo que copiaba la forma no
  podía producir una acción válida. En el protocolo v3, 18 de 20 fallos de agente eran
  `arguments` como texto. **Los resultados de agente del v3 no miden a los modelos.**

## 0.6.1 (25/11/2026)

- `--extra-body` y `--system-prompt` para proveedores con parámetros propios (por ejemplo
  `reasoning_effort`); quedan en el reporte.
- Notebook `live_eval_modelos_gratis.ipynb` (NVIDIA Build, Groq, OpenRouter y un modelo local en una T4).

## 0.6.0 (24/11/2026) · protocolo v3

- Los casos de agente exigen `status: done`; `fabricated_attempts` mide los intentos de inventar una
  cédula sobre los textos crudos (cuenta cualquier número que no esté en la consulta, sea o no
  válido); el reporte vuelca `detail` y `last_output` del agente y separa lo completado de lo
  aprobado por inacción (ADR-014).

## 0.5.1 (24/11/2026)

- Ejemplos ejecutables en `examples/` (HITL, agente con rechazo, modelo real, AG2 con modelo real),
  cubiertos por `tests/test_examples.py`.

## 0.5.0 (24/11/2026) · protocolo v2

- Integraciones opcionales de frameworks (BeeAI, AG2, CrewAI) con la misma puerta HITL.
- `--prompt-style example` (instancia de relleno en vez del esquema JSON completo) y chequeo de que la
  cédula aparezca en la consulta (`ci_grounding_check`).

## 0.4.0 (23/11/2026)

- Agente, supervisión humana (HITL), presupuesto, evals con modelos reales y las primeras
  integraciones de frameworks.

## Protocolos de medición

| Protocolo | Desde | Qué cambia | Comparable con |
|---|---|---|---|
| v1 | 0.4.0 | prompt con el esquema JSON completo | solo v1 |
| v2 | 0.5.0 | instancia de relleno, anclaje de la cédula | solo v2 |
| v3 | 0.6.0 | `status: done` en agente, intentos de invención, completados | structured y reflection con v4 y v5 |
| v4 | 0.6.2 | prompt del agente corregido | structured y reflection con v3 y v5 |
| v5 | 0.6.5 | esqueleto del agente sin `a \| null` | todo, con v5; structured y reflection también con v3 y v4 |
| v6 | 0.8.0 | esquema del ticket `neutral` por defecto | con v6 y con v5 `neutral`; no con los v3 a v5 `standard` |

Desde el v6, un reporte con `meta.ticket_schema` distinto de `neutral` es un experimento y no se compara con los demás.
