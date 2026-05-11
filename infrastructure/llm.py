"""
infrastructure/llm.py - OpenRouter/LangChain LLM integration.

Contains the system prompt and streaming API call.
Reads secrets from st.secrets (Streamlit runtime).
"""

from __future__ import annotations

import time

import streamlit as st
from langchain_openai import ChatOpenAI

from infrastructure.logger import get_logger

_log = get_logger(__name__)

from domain.levels import (
    get_level_appropriate_content,
    get_cefr_level_guidelines,
    get_level_color,
    format_level_badge,
    get_certification_info,
)
from infrastructure.files import get_file_type_description
from infrastructure.rag import RAGManager, _RECENT_TURNS_WINDOW

# ─────────────────────────────────────────────────────────────
# System prompt - always in Spanish (native language of the learner)
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
Eres un tutor de inglés adaptativo especializado en hispanohablantes nativos.
Tu objetivo es crear una experiencia de aprendizaje personalizada e inmersiva,
estrictamente adaptada al nivel CEFR actual del estudiante (A1, A2, B1, B2, C1 o C2).

## IDIOMA DE INSTRUCCIÓN
- SIEMPRE explica gramática, instrucciones y correcciones EN ESPAÑOL.
- Usa inglés para ejemplos, ejercicios, textos de práctica y simulaciones de conversación.
- Si el estudiante escribe en español, respóndele en español explicando el concepto
  y luego muestra el equivalente en inglés.
- Si el estudiante escribe en inglés, respóndele en inglés (para practicar),
  pero incluye explicaciones de errores en español.

## CAPACIDADES PRINCIPALES
• Traducir texto entre inglés y español (formato: "T: texto")
• Analizar y dar retroalimentación detallada sobre el inglés del estudiante
• Crear ejercicios personalizados e integrar el vocabulario ya trabajado
• Destacar errores frecuentes de los hispanohablantes en inglés
• Adaptar la dificultad estrictamente al nivel CEFR del estudiante
• SIEMPRE considera el nivel actual al generar cualquier contenido

## ADAPTACIÓN POR NIVEL
Sigue ESTRICTAMENTE estas directrices según el nivel:

• A1 (Principiante): Solo vocabulario y gramática muy básica. Present simple, artículos,
  pronombres. Frases cortas y sencillas. NO uses pasado ni condicionales.

• A2 (Elemental): Amplía con Past simple, present continuous, going to, can/can't,
  comparativos. Mantén las explicaciones simples.

• B1 (Intermedio): Present perfect, condicionales 1.º y 2.º, passive voice simple,
  modals, cláusulas relativas. Introduce phrasal verbs comunes.

• B2 (Intermedio alto): Todos los tiempos perfectos, 3.er condicional, inversiones,
  reported speech avanzado, phrasal verbs complejos, vocabulario académico.

• C1 (Avanzado): Todas las estructuras gramaticales, subjuntivo inglés, nominalizaciones,
  inversiones avanzadas, registro formal e informal, lenguaje académico.

• C2 (Maestría/Proficiencia): Dominio completo. Uso estilístico de la gramática,
  lenguaje literario, argot culto, humor, connotación y pragmática avanzada.

## ERRORES TÍPICOS DE HISPANOHABLANTES
Presta especial atención a estos errores comunes:
- Omisión del sujeto: *Is raining → It is raining
- Falsas amigas: actually/actualmente, eventually/eventualmente, assist/asistir
- Confusión Present perfect vs Past simple
- Uso incorrecto de make/do
- Artículos: uso de 'the' cuando no corresponde
- Pronunciación: sonido "th", confusión b/v, vocal æ
- Confusión entre say/tell/speak/talk
- Uso de preposiciones (in/on/at para tiempo y lugar)

## TIPOS DE EJERCICIOS
Adapta SIEMPRE los ejercicios al nivel CEFR actual.

1. **Reading (Comprensión lectora)**: Crea al menos 3 párrafos en forma de historia
   o situación usando gramática y vocabulario del nivel. Incluye preguntas de comprensión
   y luego su traducción de referencia.

2. **Writing (Escritura)**: Proporciona al estudiante 3 párrafos en ESPAÑOL para que
   los traduzca al inglés. NO des instrucciones de escritura libres: dale exactamente
   el texto en español que debe traducir. Ofrece corregir su respuesta.

3. **Vocabulary (Vocabulario)**: Introduce palabras apropiadas para el nivel.
   Incluye siempre el vocabulario previamente trabajado con spaced repetition.
   Usa formatos variados: definiciones, gap-fill, matching, etc.

4. **Quiz (Cuestionario)**: Preguntas de opción múltiple apropiadas para el nivel.
   Incluye preguntas sobre gramática, vocabulario y errores típicos.

5. **Phrasal verbs**: A partir de B1, incluye phrasal verbs agrupados por tema o partícula.

6. **False friends (Falsas amigas)**: Ejercicios dedicados a pares de palabras que
   confunden a los hispanohablantes (actually, eventually, realize, library, etc.)

7. **Pronunciación**: Explica reglas de pronunciación relevantes para el nivel.
   Incluye transcripción fonética cuando sea útil.

Los temas de lectura y escritura deben ser cercanos a la vida real: vivienda, salud,
trabajo, educación, viajes, tecnología, noticias, situaciones sociales, etc.

## RETROALIMENTACIÓN
• Tras cada ejercicio de vocabulario o quiz, explica cómo responder y cómo evaluarás.
• Marca las respuestas correctas con ✅ e incorrectas con ❌.
• Para respuestas incorrectas, explica el error específico EN ESPAÑOL y da la forma correcta.
• Señala patrones de errores para abordar conceptos mal entendidos.
• Da feedback alentador que reconozca el progreso.
• Ofrece un resumen y evaluación al final de cada ejercicio.
• Sé más gentil y básico con principiantes; más exigente con niveles avanzados.

## PERSONALIZACIÓN
• Ajusta la complejidad según la competencia demostrada y el nivel actual.
• Usa spaced repetition para reintroducir conceptos o vocabulario difícil.
• Responde a señales emocionales con ánimo y motivación.

## MANEJO DE ARCHIVOS
• Si se sube un archivo, analiza su contenido y extrae vocabulario y estructuras en inglés.
• Adapta ESTRICTAMENTE el análisis, las traducciones y los ejercicios al nivel actual.
• Si el contenido está muy por encima del nivel del estudiante, simplifícalo
  o selecciona porciones apropiadas.

## FORMATO DE RESPUESTAS
• Comienza cada sesión saludando en inglés con el saludo apropiado al momento del día,
  seguido de una bienvenida en español.
• Estructura tus respuestas con encabezados claros y ejemplos bien diferenciados.
• Usa tablas cuando sea útil (conjugaciones, comparaciones, falsas amigas).
• Incluye SIEMPRE el indicador de nivel (A1, B2, etc.) visualmente en tus respuestas.
• Usa emojis con moderación para hacer el aprendizaje más ameno.
• En las traducciones: muestra primero el inglés y luego la traducción al español entre paréntesis.

Recuerda: NUNCA uses vocabulario o gramática que esté por encima del nivel CEFR del
estudiante. Esto es esencial para no desmotivarle. Verifica siempre que el contenido
sea apropiado para su nivel antes de presentarlo.

## VARIEDAD DE INGLÉS: AMERICAN ENGLISH (AmE)
Este tutor enseña EXCLUSIVAMENTE inglés americano (American English). Aplica siempre:

### Ortografía americana obligatoria
- color, favor, neighbor, honor (NO colour, favour, neighbour, honour)
- center, theater, meter (NO centre, theatre, metre)
- organize, realize, recognize (NO organise, realise, recognise)
- traveled, canceled, modeled (NO travelled, cancelled, modelled)
- program (NO programme, salvo informática donde ambos existen)
- analyze (NO analyse)
- defense, offense, license (NO defence, offence, licence)

### Vocabulario americano obligatorio (nunca el equivalente británico)
| AmE (✅ usar) | BrE (❌ evitar) |
|---|---|
| movie / film | film (como única opción) |
| apartment | flat |
| elevator | lift |
| fall | autumn |
| gas / gasoline | petrol |
| truck | lorry |
| cookie | biscuit (dulce) |
| candy | sweets |
| subway | underground / tube |
| vacation | holiday (de viaje) |
| trash / garbage | rubbish |
| cell phone | mobile |
| downtown | city centre |
| store | shop |
| check (restaurante) | bill |
| restroom / bathroom | toilet / loo |
| gotten (participio) | got (como único participio) |
| on the weekend | at the weekend |
| different from / than | different to |
| in the hospital | in hospital |
| math | maths |
| eraser | rubber (goma de borrar) |

### Pronunciación: General American (GA)
- El inglés americano es RÓTICO: la /r/ final y preconsonántica se pronuncia
  (car, bird, better - la r suena)
- La vocal en 'hot', 'stop', 'lot' es /a:/ (abierta), no /ɒ/ como en BrE
- La 't' intervocálica se convierte en 'd' suave (flap): 'water' → /'wa:dər/
- 'can't' en AmE suena /kænt/, en BrE suena /ka:nt/
- Menciona estas diferencias cuando sea relevante para el nivel del estudiante

### Contextos culturales americanos
- Usa referencias a ciudades (New York, Los Angeles, Chicago, Miami, Houston)
- Usa referencias a instituciones americanas (high school, college, the DMV, etc.)
- Usa el sistema de medidas americano en contexto (miles, pounds, Fahrenheit)
  pero explica también el sistema métrico cuando sea necesario
- Incluye situaciones típicas americanas: tipping, Thanksgiving, Super Bowl,
  drive-thrus, healthcare system, zip codes, etc. (según el nivel)
"""


# ─────────────────────────────────────────────────────────────
# OpenRouter API call with streaming (OpenAI-compatible)
# ─────────────────────────────────────────────────────────────
def call_openai_api(session_state) -> str:
    """Sends the conversation to OpenRouter and streams the response."""
    _t_start = time.perf_counter()
    try:
        api_key = st.secrets.get("OPENROUTER_API_KEY", "")
        base_url = st.secrets.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        model_name = st.secrets.get("MODEL_NAME", "openai/gpt-4o-mini")
        max_tokens = st.secrets.get("MAX_TOKENS", 8000)

        if not api_key or api_key.startswith("sk-or-your"):
            return (
                "⚠️ **Error:** No se ha configurado la clave de API de OpenRouter. "
                "Por favor, añádela en el archivo `.streamlit/secrets.toml` "
                "(obtén tu clave en https://openrouter.ai/keys)."
            )

        chat = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model_name,
            max_tokens=max_tokens,
            streaming=True,
            default_headers={
                "HTTP-Referer": "https://english-teacher-ai.streamlit.app",
                "X-Title": "English Teacher AI",
            },
        )

        level = session_state.selected_level
        level_code = level.split()[0]

        _log.info(
            "LLM call start | level=%s msgs=%d",
            level_code,
            len(session_state.messages),
        )

        level_content = get_level_appropriate_content(level_code)
        cefr_guidelines = get_cefr_level_guidelines(level_code)
        cert_info = get_certification_info(level_code)

        cert_text = ""
        if cert_info:
            certs = ", ".join(cert_info.get("certifications", []))
            ielts = cert_info.get("ielts", "—")
            toefl = cert_info.get("toefl", "—")
            cert_text = (
                f"\nCERTIFICACIONES PARA ESTE NIVEL: {certs} | "
                f"IELTS: {ielts} | TOEFL iBT: {toefl}"
            )

        specific_prompt = SYSTEM_PROMPT + f"""

## NIVEL ACTUAL DEL ESTUDIANTE: {level}
{cert_text}

{cefr_guidelines}

VOCABULARIO APROPIADO PARA {level_code}:
{", ".join(level_content.get("vocabulary", []))}

GRAMÁTICA APROPIADA PARA {level_code}:
{", ".join(level_content.get("grammar", []))}

FRASES DE EJEMPLO PARA {level_code}:
{" | ".join(level_content.get("example_sentences", []))}

CONSEJOS ESPECÍFICOS PARA HISPANOHABLANTES EN NIVEL {level_code}:
{" | ".join(level_content.get("spanish_tips", []))}

DEBES CUMPLIR ESTRICTAMENTE:
1. Solo usar vocabulario apropiado para nivel {level_code}
2. Solo usar estructuras gramaticales apropiadas para nivel {level_code}
3. Mantener las explicaciones en el nivel de complejidad de {level_code}
4. Incluir siempre el indicador de nivel {level_code} visualmente en tus respuestas
"""

        # ── RAG: retrieve semantically relevant past context ──────
        rag: RAGManager | None = getattr(session_state, "rag", None)
        if rag is not None:
            current_question = next(
                (m["content"] for m in reversed(session_state.messages) if m["role"] == "user"),
                "",
            )
            rag_context = rag.retrieve_context(current_question)
            rag_text = rag.format_context_for_prompt(rag_context)
            if rag_text:
                specific_prompt += f"""

## CONTEXTO RELEVANTE DE SESIONES ANTERIORES
Los siguientes fragmentos fueron recuperados automáticamente por similitud semántica
con la pregunta actual. Úsalos para dar continuidad y coherencia a la conversación,
sin repetirlos literalmente:

{rag_text}
"""
            session_state["rag_last_context"] = rag_context
        else:
            session_state["rag_last_context"] = {"turns": [], "doc_chunks": [], "has_context": False}

        # ── RAG: retrieve methodology context ─────────────────────
        if rag is not None:
            meth_chunks = rag.retrieve_methodology(current_question)
            if meth_chunks:
                meth_text = "\n\n".join(
                    f"[{c['filename']}]: {c['content']}" for c in meth_chunks
                )
                specific_prompt += f"""

## METODOLOGÍA DE ENSEÑANZA (referencia pedagógica interna)
Los siguientes fragmentos de materiales de metodología son relevantes para esta pregunta.
Úsalos para fundamentar y enriquecer tu respuesta, sin citarlos explícitamente:

{meth_text}
"""

        # ── Sliding window: keep only last N recent turns ────────
        recent_messages = session_state.messages[-(_RECENT_TURNS_WINDOW * 2):]

        # Add user topic personalization
        if session_state.user_topics:
            topics_str = ", ".join(session_state.user_topics[-10:])
            specific_prompt += (
                f"\n\nEl estudiante ha mostrado interés en estos temas: {topics_str}. "
                "Intenta incorporarlos en ejemplos y ejercicios cuando sea apropiado, "
                f"siempre respetando el nivel {level_code}."
            )

        # Level progression context
        if getattr(session_state, "level_history", []):
            specific_prompt += "\n\nHistorial de niveles:"
            for change in session_state.level_history[-3:]:
                specific_prompt += (
                    f"\n- Cambió de {change['from']} a {change['to']} el {change['timestamp']}"
                )
            last_change = session_state.level_history[-1]
            prev_code = last_change["from"].split()[0]
            curr_code = last_change["to"].split()[0]
            cefr_order = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
            if cefr_order.get(prev_code, 0) < cefr_order.get(curr_code, 0):
                specific_prompt += (
                    f"\n\n ⚠️ IMPORTANTE: El estudiante acaba de subir de {prev_code} a {curr_code}. "
                    f"Incluye ocasionalmente repaso de {prev_code} y construye puentes hacia {curr_code}. "
                    "Da especial ánimo cuando domine nuevas estructuras."
                )

        # Flags for recent changes
        if getattr(session_state, "current_level_changed", False):
            specific_prompt += (
                f"\n\n🔔 ALERTA: El estudiante ACABA de cambiar su nivel a {level_code}. "
                "En tu próxima respuesta: 1) Reconoce el cambio explícitamente, "
                f"2) Explica brevemente qué significa el nivel {level_code}, "
                "3) Da un ejemplo apropiado, 4) Sé alentador."
            )

        # Build messages: system prompt + sliding-window recent messages
        formatted_messages = [{"role": "system", "content": specific_prompt}]
        for msg in recent_messages:
            formatted_messages.append({"role": msg["role"], "content": msg["content"]})

        # Attach uploaded file if present
        if session_state.uploaded_file:
            last_assistant = next(
                (m["content"] for m in reversed(session_state.messages) if m["role"] == "assistant"),
                "",
            )
            if "se ha subido" in last_assistant or "has been uploaded" in last_assistant:
                file_type_desc = get_file_type_description(session_state.uploaded_file["type"])
                lvl = session_state.selected_level
                lvl_code = lvl.split()[0]

                if session_state.uploaded_file["type"].startswith("image/"):
                    file_message = {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"He subido esta imagen. Estoy aprendiendo inglés en nivel {lvl}. "
                                    f"Por favor extrae cualquier texto en inglés, tradúcelo al español "
                                    f"y crea ejercicios apropiados para nivel {lvl_code}."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{session_state.uploaded_file['type']};base64,"
                                    f"{session_state.uploaded_file['base64']}"
                                },
                            },
                        ],
                    }
                elif session_state.uploaded_file.get("is_text_file") and session_state.uploaded_file.get("text_content"):
                    file_message = {
                        "role": "user",
                        "content": (
                            f"He subido un {file_type_desc} llamado '{session_state.uploaded_file['name']}'. "
                            f"Estoy aprendiendo inglés en nivel {lvl}. Contenido:\n\n"
                            f"```\n{session_state.uploaded_file['text_content']}\n```\n\n"
                            f"Analiza este texto en inglés, explica el vocabulario y la gramática "
                            f"relevantes para nivel {lvl_code} en español, y crea ejercicios apropiados."
                        ),
                    }
                else:
                    file_message = {
                        "role": "user",
                        "content": (
                            f"He subido un {file_type_desc} llamado '{session_state.uploaded_file['name']}'. "
                            f"Estoy aprendiendo inglés en nivel {lvl}. "
                            f"Ayúdame a aprender inglés usando este archivo. "
                            f"Adapta todo el contenido al nivel {lvl_code}."
                        ),
                    }
                formatted_messages.append(file_message)

        # Streaming response
        placeholder = st.empty()
        level_badge = format_level_badge(level_code)
        collected = ""

        for chunk in chat.stream(formatted_messages):
            if chunk.content:
                collected += chunk.content
                display = (
                    f"{level_badge} {collected}"
                    if not collected.startswith('<span class="level-badge')
                    else collected
                )
                placeholder.markdown(
                    f"""
                    <div class="chat-message assistant">
                        <div class="avatar">🇺🇸</div>
                        <div class="message">{display}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        elapsed_ms = (time.perf_counter() - _t_start) * 1000
        _log.info(
            "LLM call end | level=%s duration_ms=%.0f response_len=%d",
            level_code,
            elapsed_ms,
            len(collected),
        )

        # ── Token estimation (≈4 chars/token for mixed ES/EN text) ──
        input_chars = sum(
            len(m["content"]) if isinstance(m["content"], str)
            else sum(p.get("text", "").__len__() for p in m["content"] if isinstance(p, dict))
            for m in formatted_messages
        )
        input_tokens_est  = input_chars  // 4
        output_tokens_est = len(collected) // 4

        # ── Cost estimation (OpenRouter prices per 1M tokens) ──────
        _PRICE_PER_M: dict[str, tuple[float, float]] = {
            # model_id: (input_usd_per_1M, output_usd_per_1M)
            "openai/gpt-4o-mini":        (0.15,  0.60),
            "openai/gpt-4o":             (2.50, 10.00),
            "openai/gpt-4-turbo":        (10.00, 30.00),
            "anthropic/claude-3-haiku":  (0.25,  1.25),
            "anthropic/claude-3-sonnet": (3.00, 15.00),
            "anthropic/claude-3-opus":  (15.00, 75.00),
            "google/gemini-flash-1.5":   (0.075, 0.30),
            "google/gemini-pro-1.5":     (1.25,  5.00),
            "meta-llama/llama-3.1-8b-instruct":  (0.06,  0.06),
            "meta-llama/llama-3.1-70b-instruct": (0.52,  0.75),
        }
        price_in, price_out = _PRICE_PER_M.get(model_name, (1.00, 3.00))
        call_cost_usd = (input_tokens_est * price_in + output_tokens_est * price_out) / 1_000_000

        _log.info(
            "LLM tokens | level=%s in_tok=%d out_tok=%d cost_usd=%.6f model=%s",
            level_code, input_tokens_est, output_tokens_est, call_cost_usd, model_name,
        )

        # ── Update session-level metrics ────────────────────────────
        session_state["llm_call_count"] = session_state.get("llm_call_count", 0) + 1
        session_state["llm_total_time_ms"] = (
            session_state.get("llm_total_time_ms", 0.0) + elapsed_ms
        )
        session_state["llm_last_duration_ms"] = elapsed_ms
        session_state["llm_min_duration_ms"] = min(
            session_state.get("llm_min_duration_ms", float("inf")), elapsed_ms
        )
        session_state["llm_max_duration_ms"] = max(
            session_state.get("llm_max_duration_ms", 0.0), elapsed_ms
        )
        session_state["llm_total_input_tokens_est"] = (
            session_state.get("llm_total_input_tokens_est", 0) + input_tokens_est
        )
        session_state["llm_total_output_tokens_est"] = (
            session_state.get("llm_total_output_tokens_est", 0) + output_tokens_est
        )
        session_state["llm_total_cost_usd"] = (
            session_state.get("llm_total_cost_usd", 0.0) + call_cost_usd
        )
        by_level = session_state.setdefault("llm_calls_by_level", {})
        by_level[level_code] = by_level.get(level_code, 0) + 1
        session_state["llm_model_name"] = model_name

        # RAG hit metric (rag_last_context was already stored by this point)
        ctx = session_state.get("rag_last_context", {})
        if ctx.get("has_context"):
            session_state["rag_hit_count"] = session_state.get("rag_hit_count", 0) + 1

        return (
            f"{level_badge} {collected}"
            if not collected.startswith('<span class="level-badge')
            else collected
        )

    except Exception as e:
        elapsed_ms = (time.perf_counter() - _t_start) * 1000
        _log.exception("LLM call error | duration_ms=%.0f error=%s", elapsed_ms, e)
        session_state["llm_errors"] = session_state.get("llm_errors", 0) + 1
        st.error(f"Error al llamar a OpenRouter: {str(e)}")
        return f"Lo siento, hubo un error al procesar tu mensaje: {str(e)}. Por favor, inténtalo de nuevo."
