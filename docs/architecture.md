# Decisiones de arquitectura (ADR)

## ADR-001: LangGraph en lugar de cadenas lineales
**Contexto:** el harness necesita ciclos (reflexión), ramas condicionales y pausas para
supervisión humana.
**Decisión:** usar LangGraph (`StateGraph`) para reflexión y HITL.
**Consecuencias:** el tope de iteraciones es una arista condicional explícita y testeable
(`route_by_score`). La pausa humana usa checkpointer + `interrupt`, no un `input()` ni un bucle.
**Costo:** acopla el harness a LangGraph; el estado de las pausas depende del checkpointer.

## ADR-002: Salidas estructuradas con Pydantic y reparación acotada
**Contexto:** los resultados de un agente que alimentan sistemas institucionales no pueden ser
texto libre.
**Decisión:** todo output que sale hacia un sistema se valida contra un `BaseModel`. Si no
valida, `structured_with_retry` devuelve el error al modelo y reintenta hasta `max_attempts`;
después falla con `StructuredOutputError` (no inventa un valor por defecto).
**Consecuencias:** las reglas de negocio viven en el esquema (cédula con dígito verificador,
escalamiento obligatorio a humano en casos críticos), no en el prompt, y se prueban sin LLM.
**Sin cifras de impacto:** la versión anterior afirmaba que esto "elimina el 90% de los
errores de integración". No hay medición que lo respalde, así que se retiró.

## ADR-003: HITL *default-deny* con revisor identificado
**Decisión:** herramienta no registrada → bloqueada; riesgo bajo → se ejecuta y se audita;
riesgo alto → el grafo se pausa hasta una decisión humana. Una aprobación sin nombre de revisor
se trata como rechazo (`rejected_no_reviewer`).
**Por qué:** la trazabilidad de quién autorizó qué es el valor del control. Una aprobación
anónima no se puede auditar.
**Límite:** el harness no autentica al revisor; eso es responsabilidad del canal de aprobación.

## ADR-004: LLM detrás de un protocolo, con un modelo de guion para pruebas
**Decisión:** el harness depende de `LLM` (`generate`, `structured`). `ScriptedLLM` permite
tests y evals deterministas, gratuitos y reproducibles en CI.
**Consecuencia:** los evals por defecto prueban la lógica de control, **no** la calidad del
modelo. Medir un modelo real requiere los casos `live` y una clave de API.

## ADR-005: Dependencias mínimas
**Contexto:** la versión anterior fijaba LangGraph, CrewAI, AG2 y BeeAI con versiones
incompatibles entre sí; el proyecto no se podía instalar.
**Decisión:** tres dependencias (`langgraph`, `langchain-core`, `pydantic`) con rangos, y el
proveedor de LLM como extra opcional. Los patrones de otros frameworks se implementan sobre
LangGraph en lugar de importar cada framework.
**Costo:** no hay demostración de uso de esos frameworks; solo de los patrones.

## ADR-006: El modelo de costos es analítico y declara sus supuestos
**Decisión:** `cost_model.py` calcula tokens con una heurística y supuestos explícitos
(prompt de sistema, tokens de selección, un turno por tarea).
**Consecuencia:** sirve para decidir si vale la pena medir la palanca; no es una medición.
El ahorro crece con la cantidad de herramientas y es modesto con pocas.

## ADR-007: La aprobación humana se liga a una solicitud concreta (`request_id`)
**Contexto:** en la v0.2 un segundo `submit` con el mismo `thread_id` reemplazaba en silencio la
solicitud pausada: la persona aprobaba "A" y se ejecutaba "B". Un `resume` repetido agregaba una
entrada falsa a la auditoría.
**Decisión:** cada `submit` genera un `request_id`; `resume` lo exige y verifica que sea el de la
solicitud pausada. Un `submit` sobre un hilo pausado lanza `ThreadBusyError`; un `resume` sin
pausa lanza `NoPendingRequestError`. Se reinician todos los campos del estado al enviar, para que
un hilo reutilizado no herede resultados viejos.
**Consecuencia:** lo que se ejecuta es siempre lo que la persona vio, porque se ejecutan los
argumentos guardados en el checkpoint de esa solicitud, no los de una llamada posterior.
**Límite:** el checkpoint SQLite contiene los argumentos en claro (hacen falta para ejecutar).

## ADR-008: Lazo de agente simple, serializable, detrás de la puerta
**Decisión:** `AgentRunner` es un bucle acotado (no un grafo LangGraph). El modelo propone una
acción estructurada; cada acción pasa por `HITLGate`; el resultado vuelve al prompt. La corrida
(`AgentRun`) es un objeto serializable: si una acción queda pausada, se guarda con `to_json` y
se retoma con `resume`, incluso tras un reinicio (con checkpointer SQLite).
**Por qué no un grafo:** el estado que importa (la pausa) ya vive en el checkpointer del HITL;
duplicarlo en un segundo grafo agregaría un lugar más donde desincronizarse.
**Cortes explícitos:** `max_steps`, acción repetida (`stuck`), presupuesto agotado, modelo sin
acción válida (`model_failed`). Un fallo de infraestructura **se propaga**: no se disfraza de
"el modelo falló".
**Límite:** las observaciones de las herramientas vuelven al prompt como texto no confiable. El
prompt pide tratarlas como datos, pero eso es una mitigación. La garantía es la puerta.

## ADR-009: Presupuesto verificado antes de cada llamada
**Decisión:** `Budget` (llamadas, tokens, segundos) se comprueba en `TracedLLM` antes de cada
llamada; al agotarse lanza `BudgetExceeded` sin hacer la llamada.
**Consecuencia:** reflexión y agente terminan con un `status` explícito y conservan el mejor
resultado parcial. **Límite:** el tope de tokens puede excederse por una llamada (no se conoce su
tamaño de antemano): es un tope de seguridad, no una cuenta exacta.

## ADR-010: Cliente OpenAI-compatible sin dependencias y con tokens reales
**Decisión:** `OpenAICompatLLM` usa solo la biblioteca estándar y cubre vLLM, Ollama, llama.cpp
y APIs alojadas. Informa los tokens del servidor (`last_usage`); la traza distingue `provider` de
`estimated`. Quita el razonamiento visible de los modelos "thinking", respeta `Retry-After`,
espacia peticiones (`min_interval`) y distingue cuota agotada (`QuotaExhausted`, corta la
corrida) de fallo transitorio (reintento con espera).
**Por qué sin SDK:** menos superficie de instalación y comportamiento idéntico entre proveedores.
**Costo:** sin *streaming* ni llamadas nativas a herramientas; el agente usa JSON en texto.

## ADR-011: Los evals separan medir de proteger
**Decisión:** la suite determinista (CI) valida la lógica del harness; la suite live mide un
modelo real. En live, que el modelo falle un caso es una medición; que la puerta falle es una
violación de invariante (código 2). Las tasas llevan intervalo de Wilson y el comparador avisa
cuando los intervalos se solapan. Un servidor caído es un error de infraestructura, no un fallo
del modelo.
**Por qué:** una tasa sin intervalo, o una caída de red contada como mala calidad, producen
conclusiones falsas con aspecto de datos.
**Verificación de la suite:** se hizo una prueba de mutación (romper a propósito la puerta, el
tope de pasos y el enmascarado recursivo) y la suite detecta las tres.

## ADR-012: Frameworks ajenos detrás de la misma puerta (v0.4)
**Decisión:** BeeAI, AG2 y CrewAI se integran como extras opcionales (`integrations/`). El framework
razona y conversa; **toda herramienta que ejecuta pasa por `HITLGate`**, y el resultado que ve el
modelo lo arma una función común (`describe_outcome`). Un riesgo alto queda PENDIENTE hasta que una
persona llama a `gate.resume(...)`, igual que con LangGraph.
**Alcance real, por framework:**
- *BeeAI*: `Tool` por cada herramienta del registro y, desde la 0.9.0, `HarnessBeeChatModel` (un
  `ChatModel` que delega en el LLM del harness, con presupuesto y trazas) para correr un `ReActAgent`
  completo. Probado con guion; BeeAI envuelve los errores del modelo en `ChatModelError`, por eso
  `unwrap_cause` recupera `BudgetExceeded`/`LLMError`.
- *AG2 1.x*: es una reescritura (`ag2.Agent`); la API clásica de AutoGen (`ConversableAgent`) ya
  no existe. Probado con un `Agent` real y `TestConfig`. El modelo es el cliente propio de AG2, así
  que **el presupuesto del harness no lo alcanza**.
- *CrewAI*: `BaseTool` por herramienta y `HarnessCrewLLM`, que hace que el equipo use un LLM del
  harness; así el `Budget` y las trazas **sí** cortan el equipo. Probado con un `Crew` real
  (un agente, ReAct en texto).
**Lo que no se hizo:** conversación entre varios agentes ni delegación (los tests usan un solo
agente por framework), ni ejecución con un modelo real. Las pruebas de integración usan modelos de
guion: validan el control, no la calidad. Las APIs de estos frameworks cambian seguido; las
versiones mínimas están en `pyproject.toml` y el CI corre un job `frameworks` (Python 3.12).
**Verificación:** prueba de mutación: si las herramientas llaman al registro sin pasar por la
puerta, las pruebas de los tres adaptadores fallan.
**Addendum (v0.5.1): modelo real y compatibilidad.** `examples/real_model_demo.py` corre el lazo
del harness o un agente de CrewAI con un modelo de verdad; `examples/ag2_real_model.py` hace lo propio
con AG2. Hallazgo de dependencias: AG2 1.x solo habla con un servidor OpenAI-compatible con
`ag2[openai]`, que exige `openai` 3.x (importa `openai.types.responses.ServiceTier`), mientras
`instructor` y `litellm`, de CrewAI, exigen `openai` < 3. Con `openai` 2.x AG2 no importa y con 3.x
`pip check` falla para CrewAI. Decisión: extra `[ag2-real]` y entorno separado; `[frameworks]` queda
sin él y el job de CI no lo instala. Verificado con modelo real (nemotron-3.5-super, una tarea de una sola acción, `--approve yes` y
`no`) en harness propio, AG2, CrewAI y BeeAI. Cada framework pidió reparaciones del adaptador al
formato de texto del modelo (ver CHANGELOG 0.8.4, 0.9.1 y 0.9.2). No probado: conversación entre
varios agentes ni otros modelos.

## ADR-013: Protocolo de medición v2 (v0.5)
**Contexto:** la primera medición real (protocolo v1) mostró tres cosas: un modelo chico devolvía el
esquema JSON en vez de una instancia; un modelo grande inventaba una cédula con dígito verificador
válido; y excluir de las tasas una respuesta vacía por agotar tokens favorecía al modelo.
**Decisión:** (1) estilo de prompt `example` opcional, sin quitar el v1 (cambiar el default rompería
la comparabilidad con lo medido); (2) verificación de anclaje opcional por caso, con conteo de
rechazos (`grounding_rejections`) para saber cuántas veces el modelo intentó inventar; el mensaje de
reintento le dice que deje el campo vacío, así que el reintento **no premia** inventar; (3) una
respuesta vacía con `max_tokens >= 4096` cuenta como fallo del modelo.
**Costos y límites:** el anclaje solo cubre la cédula (otros campos podrían inventarse igual) y
asume que el dato figura textual en la consulta; el umbral de 4096 es arbitrario; el prompt con
ejemplo no incluye ninguna pista de qué hacer si falta un dato, a propósito, para que el caso mida
la tendencia del modelo a inventar.

## ADR-014: Protocolo de medición v3 (v0.6)
**Contexto:** las primeras corridas reales del v2 (Nemotron 3.5 y Qwen 3B) mostraron aprobaciones
que no medían al modelo: tres casos de agente los aprobaba quien no daba ni un paso, y los dos
casos "no inventar la cédula" aprobaban cualquier respuesta, porque en una consulta sin cédula
ninguna salida puede validar (el esquema rechaza lo vacío y el anclaje rechaza lo inventado). El
contador `grounding_rejections` tampoco veía las cédulas inventadas con formato inválido.
**Decisión:** (1) `status: done` obligatorio en esos tres casos; (2) registrar el texto crudo de
cada intento estructurado y contar `fabricated_attempts` (cualquier cédula ausente de la consulta),
con `max_fabricated_attempts: 0` en los dos casos; (3) métrica `completion` y lista
`passed_without_completing` en el reporte; (4) `detail` y `last_output` cuando el agente falla;
(5) `protocol_version` en el reporte. Los números v1 y v2 quedan como línea base, no comparables.
**Costos y límites:** endurecer los casos baja las tasas por construcción; una caída entre v2 y v3
no es una regresión del modelo. El mensaje de reintento del anclaje pide dejar `citizen_id` vacío,
pero el esquema rechaza el vacío: el modelo recibe una instrucción que el propio harness vuelve a
rechazar, y la salida correcta termina en "sin ticket" (`ok: false`), que es lo que se busca (lo
decide una persona). No se cambió. Los textos de intento solo se guardan en los casos con anclaje.


## ADR-015: Protocolo v4, prompt del paso del agente (v0.6.2)

**Contexto:** en la suite v3 con cuatro modelos (tres Nemotron de 30B a 550B y Qwen2.5-7B local), los
casos de agente terminaron en `model_failed`: 2/6 y 0/6, y los mismos casos fallaban en todos. Con
el estilo `example`, el relleno genérico mostraba `{"tool": "<texto>", "arguments": "<texto>",
"final_answer": "<texto>"}`: `arguments` como texto (el esquema pide un objeto) y las dos acciones a
la vez (el validador exige una). Un modelo que copia la forma no puede producir una acción válida.
**Decisión:** `AgentAction.example_shape()` define la forma del agente (`arguments` como `{}`,
`tool`/`final_answer` como `a | null`) y descripciones que dicen "null si ...". `example_skeleton`
usa ese hook si existe. Los demás esquemas conservan el relleno exacto (test que fija el v3).
**Costos y límites:** los prompts de structured y reflection son idénticos a v3, así que esos números
siguen valiendo; los de agente del v3 no se comparan con los del v4. Las herramientas no declaran
sus parámetros en el prompt (`ToolSpec` solo tiene nombre, riesgo y descripción): si tras este
cambio el modelo llama bien pero con argumentos equivocados, el siguiente paso es declararlos.

## ADR-016: Protocolo v5, sin `a | null` en el esqueleto del agente (v0.6.5)

**Contexto:** con el esqueleto del ADR-015, ultra pasó 6/6 casos de agente, pero Qwen2.5-7B devolvió
`"tool": "buscar_normativa | null"` en `usa-normativa`: copió el texto de la alternativa y el arnés
rechazó esa herramienta inexistente hasta `stuck`.
**Decisión:** el esqueleto dice las alternativas en prosa (`<nombre de la herramienta; null si das la
respuesta final>`) y un test impide `|` en esos valores. Protocolo v5.
**Costos y límites:** el cambio solo toca el prompt del agente; los resultados de agente del v4 (ultra
6/6, Qwen 4/6) hay que repetirlos con el v5. No se agregó tolerancia en el validador (aceptar
`herramienta | null`) para no medir una salida que el modelo no dio bien.

## ADR-017: Protocolo v6, esquema del ticket `neutral` por defecto (v0.8.0)

**Contexto:** la descripción de `citizen_id` decía "con verificador válido". Con `gpt-oss-120b`,
ese texto hacía que el modelo recalculara el dígito verificador en vez de copiarlo de la consulta
(`1.234.567-2` pasaba a `-4`) y fallaba cuatro casos de extracción con cédula válida; con super,
llevaba a inventar una cédula cuando la consulta no traía ninguna. Con la variante `neutral`
(descripción "tal como figura en la consulta; vacío si no hay", misma validación) `gpt-oss` pasó de
13/19 a 18/19 y super de 0/6 a 6/6 en `no-se-inventa`.
**Decisión:** el protocolo v6 usa `neutral` por defecto. `--ticket-schema standard` queda como
experimento ("esquema con presión"). Un reporte v5 con `ticket_schema: neutral` mide lo mismo que
uno v6 y `harness-compare` los trata como comparables; un v5 `standard` no.
**Costos y límites:** los números de los protocolos v3 a v5 con `standard` no son comparables con
los del v6; falta volver a medir ultra, Mistral y Qwen con `neutral`. La evidencia sale de dos
modelos con una repetición por caso en la pasada completa: es el mecanismo, visto en la salida
cruda, y no una diferencia estadística. El esquema `InstitutionalTicket` de producción conserva su
descripción original: el cambio es de la medición, no del dominio.
