# 🇺🇸 English Teacher AI - American English

Tutor de **inglés americano** con IA, pensado para hispanohablantes.  
Construido con [Streamlit](https://streamlit.io) + [LangChain](https://www.langchain.com) + [OpenRouter](https://openrouter.ai).

> **Basado en** [Polyglot - Multilingual Learning Assistant](https://github.com/umairalipathan1980/Polyglot---Multilingual-Learning-Assistant)

---

## ¿Qué hace?

- Se adapta automáticamente a tu nivel CEFR (A1 → C2)
- Explica en **español** y enseña en **American English** (ortografía, vocabulario y pronunciación americanos)
- Corrige tus errores típicos de hispanohablante con explicaciones claras
- Cubre gramática, vocabulario, phrasal verbs, falsas amigas y diferencias AmE vs BrE
- Acepta archivos adjuntos (textos, PDFs, imágenes) para practicar con material real
- **Memoria semántica RAG** — recuerda automáticamente turnos anteriores relevantes y fragmentos de archivos subidos mediante ChromaDB local (sin API key)
- Exporta el historial de chat en formato Markdown
- Muestra equivalencias de certificaciones: TOEFL iBT, IELTS, Cambridge, TOEIC

---

## Niveles disponibles

| Nivel | Descripción | Certificaciones orientativas |
|:---:|---|---|
| A1 | Principiante | — |
| A2 | Elemental | — |
| B1 | Intermedio | IELTS 4.0-5.0 · TOEFL 42-71 |
| B2 | Intermedio Alto | IELTS 5.5-6.5 · TOEFL 72-94 · Cambridge FCE |
| C1 | Avanzado | IELTS 7.0-8.0 · TOEFL 95-120 · Cambridge CAE |
| C2 | Maestría | IELTS 8.5-9.0 · Cambridge CPE |

> El TOEFL iBT evalúa principalmente **American English** y es el estándar para admisiones universitarias en EE.UU.

---

## Requisitos

- Python 3.10 o superior
- Una cuenta en [OpenRouter](https://openrouter.ai) (gratuita, con créditos de prueba)

---

## Instalación

```bash
# 1. Clona el repositorio
git clone https://github.com/tu-usuario/agent-english-teacher.git
cd agent-english-teacher

# 2. Crea y activa el entorno virtual
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Instala las dependencias
pip install -r requirements.txt
```

---

## Configuración

Crea el archivo `.streamlit/secrets.toml` a partir de la plantilla:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edita `.streamlit/secrets.toml` y añade tu clave de OpenRouter:

```toml
OPENROUTER_API_KEY = "sk-or-tu-clave-aqui"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Modelo recomendado (rápido y económico)
MODEL_NAME = "openai/gpt-4o-mini"

# Otros modelos disponibles:
# MODEL_NAME = "openai/gpt-4o"
# MODEL_NAME = "anthropic/claude-3-haiku"
# MODEL_NAME = "google/gemini-flash-1.5"

MAX_TOKENS = 8000
```

Obtén tu clave en → **https://openrouter.ai/keys**

> ⚠️ **Nunca subas `secrets.toml` a ningún repositorio.** Está incluido en `.gitignore`.

---

## Uso

```bash
streamlit run app.py
```

La app se abrirá en `http://localhost:8501`.

1. Selecciona tu nivel CEFR en la barra lateral
2. Escribe tu pregunta o ejercicio en el chat
3. Puedes subir un archivo (texto, PDF, imagen) para practicar con él
4. Descarga el historial de la sesión con el botón **Exportar chat**

---

## Estructura del proyecto

La aplicación sigue una arquitectura **DDD simplificada** (Domain-Driven Design) con tres capas:

```
agent-english-teacher/
├── app.py                          # Punto de entrada Streamlit (UI / presentación)
│
├── domain/                         # 📦 Capa de Dominio - lógica pura, sin frameworks
│   ├── __init__.py
│   ├── levels.py                   # Niveles CEFR, colores, badges, certificaciones,
│   │                               #   descripciones, contenido por nivel, directrices CEFR
│   ├── conversation.py             # Entidades: ConversationTurn, LearningSession
│   └── services.py                 # Servicio de extracción de temas (inyección de dependencia)
│
├── application/                    # 🎯 Capa de Aplicación - casos de uso
│   ├── __init__.py
│   ├── teaching.py                 # process_question(): orquesta pregunta → LLM → RAG
│   └── export.py                   # get_chat_history_markdown(): exporta el historial
│
├── infrastructure/                 # 🔧 Capa de Infraestructura - servicios externos
│   ├── __init__.py
│   ├── llm.py                      # SYSTEM_PROMPT + call_openai_api() (OpenRouter + streaming)
│   ├── rag.py                      # RAGManager - ChromaDB local (./rag_store/)
│   └── files.py                    # process_uploaded_file() + get_file_type_description()
│
├── requirements.txt
├── .streamlit/
│   ├── secrets.toml                # 🔒 Tu clave de API (NO subir al repo)
│   └── secrets.toml.example        # Plantilla pública sin credenciales
└── .gitignore
```

### Flujo de dependencias

```
app.py
  ├── domain.levels          (datos CEFR, helpers HTML)
  ├── application.teaching   (process_question)
  │     ├── domain.services  (extract_topics)
  │     └── infrastructure.llm (call_openai_api)
  │           ├── domain.levels
  │           ├── infrastructure.rag
  │           └── infrastructure.files
  ├── application.export     (get_chat_history_markdown)
  ├── infrastructure.rag     (RAGManager)
  └── infrastructure.files   (process_uploaded_file)
```

---

## Modelos compatibles vía OpenRouter

Cualquier modelo disponible en OpenRouter funciona; solo cambia `MODEL_NAME` en `secrets.toml`:

| Modelo | Velocidad | Coste | Recomendado para |
|---|:---:|:---:|---|
| `openai/gpt-4o-mini` | ⚡ Rápido | 💲 Bajo | Uso general (recomendado) |
| `openai/gpt-4o` | 🐢 Medio | 💲💲 Medio | Respuestas más elaboradas |
| `anthropic/claude-3-haiku` | ⚡ Rápido | 💲 Bajo | Alternativa económica |
| `google/gemini-flash-1.5` | ⚡ Rápido | 💲 Bajo | Alternativa Google |

---

## American English vs British English

Este tutor enseña **exclusivamente American English**. Algunas diferencias clave que encontrarás:

| Tema | American English ✅ | British English ❌ |
|---|---|---|
| Vocabulario | movie, apartment, elevator, fall, gas, truck | film, flat, lift, autumn, petrol, lorry |
| Vocabulario | cookie, candy, subway, vacation, trash, cell phone | biscuit, sweets, underground, holiday, rubbish, mobile |
| Ortografía | color, center, organize, traveled, program | colour, centre, organise, travelled, programme |
| Gramática | I've **gotten** used to it · **on** the weekend | I've got used to it · **at** the weekend |
| Pronunciación | R rótica (suena en "car", "better") | R no pronunciada en posición final |

---

## Dependencias

| Paquete | Uso |
|---|---|
| `streamlit` | Interfaz web |
| `langchain` + `langchain-openai` | Integración LLM con streaming |
| `openai` | Cliente compatible con OpenRouter |
| `chromadb` | Base de datos vectorial local para RAG |
| `python-dotenv` | Variables de entorno (desarrollo local) |
| `Pillow` | Procesamiento de imágenes adjuntas |

---

## RAG - Memoria semántica de la sesión

La aplicación incluye un sistema de **Retrieval-Augmented Generation (RAG)** local basado en [ChromaDB](https://www.trychroma.com/) que da memoria semántica al tutor dentro de cada sesión.

### Cómo funciona

```
Estudiante escribe pregunta
        │
        ▼
RAGManager.retrieve_context(pregunta)
  ├── Busca turnos anteriores similares (colección conversations_*)
  └── Busca fragmentos de archivos subidos (colección documents_*)
        │
        ▼
Fragmentos relevantes se inyectan en el system prompt
        │
        ▼
LLM genera respuesta con contexto de la sesión
        │
        ▼
RAGManager.add_turn() indexa user + assistant para futuras consultas
```

### Características

| Aspecto | Detalle |
|---|---|
| Motor | ChromaDB con embedding ONNX (`all-MiniLM-L6-v2`, ~22 MB, descarga única) |
| Sin API key | El modelo de embeddings se ejecuta localmente |
| Persistencia | `./rag_store/` — los datos sobreviven reinicios dentro de la sesión |
| Colecciones | `conv-{session_id}` (turnos) · `docs-{session_id}` (archivos) |
| Ventana reciente | Los últimos **6 turnos** se pasan directamente al LLM (sin RAG) |
| Recuperación | Hasta **4 turnos** + **3 fragmentos** de documento por consulta |
| Umbral | Solo se inyectan fragmentos con distancia coseno < 0.5 |
| Archivos | Los textos subidos se trocean en bloques de ≤ 800 caracteres |

### Panel de depuración RAG

En la barra lateral aparece un panel **RAG Debug** que muestra en tiempo real:
- Número de turnos y fragmentos indexados
- Turnos recuperados en la última consulta (con distancia coseno)
- Fragmentos de documentos recuperados

### Privacidad

Los datos RAG se almacenan **únicamente en local** (`./rag_store/`). Nunca se envían a ningún servidor externo. El botón **Nueva sesión** de la barra lateral borra las colecciones ChromaDB de la sesión actual.

---

## Seguridad

- La clave de API **nunca** se expone en el frontend
- `.streamlit/secrets.toml` debe estar en `.gitignore`
- No se almacena ningún dato de la conversación fuera de la sesión del navegador

---

## Licencia

MIT — úsalo, modifícalo y compártelo libremente.
