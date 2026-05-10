"""
domain/levels.py - CEFR level value objects, content guidelines, certifications,
and badge/color helpers.

No framework dependencies. Pure Python.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# CEFR level options (ordered A1 → C2)
# ─────────────────────────────────────────────────────────────
LEVEL_OPTIONS: list[str] = [
    "A1 (Principiante)",
    "A2 (Elemental)",
    "B1 (Intermedio)",
    "B2 (Intermedio Alto)",
    "C1 (Avanzado)",
    "C2 (Maestría)",
]

LEVEL_DESCRIPTIONS: dict[str, str] = {
    "A1 (Principiante)": (
        "Puedes entender y usar expresiones muy básicas. "
        "Te presentas y haces preguntas simples sobre información personal."
    ),
    "A2 (Elemental)": (
        "Entiendes frases sobre temas de importancia inmediata (compras, trabajo, "
        "entorno familiar). Te comunicas en tareas simples y rutinarias."
    ),
    "B1 (Intermedio)": (
        "Comprendes los puntos principales en temas habituales (trabajo, ocio, viajes). "
        "Produces textos sencillos sobre temas conocidos o de interés personal."
    ),
    "B2 (Intermedio Alto)": (
        "Comprendes las ideas principales de textos complejos. Interactúas con "
        "fluidez con hablantes nativos sin esfuerzo. Nivel exigido por Cambridge FCE / IELTS 5.5-6.5."
    ),
    "C1 (Avanzado)": (
        "Comprendes textos extensos y exigentes. Te expresas de forma fluida y "
        "espontánea. Dominas el inglés académico y profesional. Cambridge CAE / IELTS 7.0+."
    ),
    "C2 (Maestría)": (
        "Comprendes prácticamente todo lo que lees o escuchas. Te expresas con "
        "precisión y naturalidad en cualquier situación. Cambridge CPE / IELTS 8.5+."
    ),
}

# ─────────────────────────────────────────────────────────────
# Color scheme for all 6 CEFR levels
# ─────────────────────────────────────────────────────────────
_LEVEL_COLORS: dict[str, str] = {
    "A1": "#4CAF50",
    "A2": "#8BC34A",
    "B1": "#2196F3",
    "B2": "#3F51B5",
    "C1": "#9C27B0",
    "C2": "#F44336",
}


def get_level_color(level_code: str) -> str:
    """Returns the hex color associated with a CEFR level."""
    return _LEVEL_COLORS.get(level_code, "#0066FF")


def format_level_badge(level_code: str) -> str:
    """Returns an HTML badge for the given CEFR level."""
    color = get_level_color(level_code)
    return (
        f'<span class="level-badge {level_code}" '
        f'style="background-color:{color};">{level_code}</span>'
    )


# ─────────────────────────────────────────────────────────────
# Certification mapping per CEFR level
# ─────────────────────────────────────────────────────────────
LEVEL_CERTIFICATIONS: dict[str, dict] = {
    "A1": {
        "certifications": ["Cambridge YLE Starters", "Trinity GESE Grade 2"],
        "ielts": "—",
        "toefl": "—",
        "toeic": "120-220",
        "cambridge": "Cambridge YLE",
    },
    "A2": {
        "certifications": ["Cambridge Key (KET)", "Trinity GESE Grade 4"],
        "ielts": "—",
        "toefl": "—",
        "toeic": "225-545",
        "cambridge": "Key (A2)",
    },
    "B1": {
        "certifications": ["Cambridge Preliminary (PET)", "Trinity ISE I"],
        "ielts": "4.0 - 5.0",
        "toefl": "42 - 71",
        "toeic": "550 - 780",
        "cambridge": "Preliminary (B1)",
    },
    "B2": {
        "certifications": ["Cambridge First (FCE)", "Trinity ISE II"],
        "ielts": "5.5 - 6.5",
        "toefl": "72 - 94",
        "toeic": "785 - 940",
        "cambridge": "First (B2)",
    },
    "C1": {
        "certifications": ["Cambridge Advanced (CAE)", "Trinity ISE III"],
        "ielts": "7.0 - 8.0",
        "toefl": "95 - 120",
        "toeic": "945 - 990",
        "cambridge": "Advanced (C1)",
    },
    "C2": {
        "certifications": ["Cambridge Proficiency (CPE)", "Trinity ISE IV"],
        "ielts": "8.5 - 9.0",
        "toefl": "—",
        "toeic": "—",
        "cambridge": "Proficiency (C2)",
    },
}


def get_certification_info(level_code: str) -> dict:
    """Returns certification info for a CEFR level."""
    return LEVEL_CERTIFICATIONS.get(level_code, {})


# ─────────────────────────────────────────────────────────────
# Level-appropriate English content (vocabulary + grammar)
# ─────────────────────────────────────────────────────────────
def get_level_appropriate_content(level_code: str) -> dict:
    """
    Returns vocabulary and grammar guidelines appropriate for each
    CEFR level when learning English as a Spanish speaker.
    """
    content: dict[str, dict] = {
        "A1": {
            "grammar": [
                "Present simple (to be, to have)",
                "Articles: a / an / the",
                "Subject pronouns (I, you, he, she, it, we, they)",
                "Basic question formation (What, Who, Where, When)",
                "Negation with 'not'",
                "Numbers 1-100, days, months",
                "Basic prepositions (in, on, at, to)",
            ],
            "vocabulary": [
                "Saludos y presentaciones (hello, my name is, nice to meet you)",
                "Familia (mother, father, brother, sister)",
                "Números y expresiones de tiempo",
                "Alimentos y bebidas comunes",
                "Colores y adjetivos básicos",
                "Verbos cotidianos (go, eat, drink, sleep, work)",
                "Países y nacionalidades",
            ],
            "example_sentences": [
                "My name is Carlos.",
                "I am from Spain.",
                "She has two brothers.",
                "Where is the supermarket?",
            ],
            "spanish_tips": [
                "En inglés el verbo cambia poco: I work, you work, he workS",
                "Los artículos 'a/an' son como 'un/una' en español",
                "'The' equivale a 'el/la/los/las'",
            ],
        },
        "A2": {
            "grammar": [
                "Past simple (regular and irregular verbs)",
                "Present continuous (I am working)",
                "Future with 'going to'",
                "Possessive adjectives and pronouns",
                "Comparative and superlative adjectives",
                "Can / can't for ability",
                "There is / there are",
            ],
            "vocabulary": [
                "Rutinas diarias y tiempo libre",
                "Ropa y compras",
                "Transporte y viajes",
                "Casa y muebles",
                "Clima y estaciones",
                "Partes del cuerpo y salud básica",
                "Trabajo y profesiones",
            ],
            "example_sentences": [
                "I went to the movies yesterday.",
                "She is studying English now.",
                "I'm going to travel to New York next year.",
                "This city is bigger than mine.",
            ],
            "spanish_tips": [
                "El 'Past simple' de verbos irregulares hay que memorizar (go→went, have→had)",
                "'Going to' equivale a 'ir a + infinitivo'",
                "El gerundio en inglés termina en -ing, como en 'estoy trabajando' → 'I am working'",
                "AmE: 'movie' (no 'film'), 'apartment' (no 'flat'), 'vacation' (no 'holiday')",
            ],
        },
        "B1": {
            "grammar": [
                "Present perfect (I have visited / have you ever...?)",
                "Past continuous (I was working when...)",
                "First and second conditional",
                "Passive voice (simple)",
                "Modal verbs (should, must, might, could)",
                "Relative clauses (who, which, that, where)",
                "Reported speech (basic)",
            ],
            "vocabulary": [
                "Trabajo y vida profesional",
                "Educación y estudios",
                "Medio ambiente y naturaleza",
                "Medios de comunicación y tecnología",
                "Emociones y opiniones",
                "Viajes y culturas",
                "Eventos actuales y noticias",
            ],
            "example_sentences": [
                "I have never been to the United States.",
                "If I had more money, I would travel more.",
                "The book was written by a famous author.",
                "She said that she was very tired.",
            ],
            "spanish_tips": [
                "El 'Present perfect' es para experiencias pasadas con relevancia al presente (como el pretérito perfecto en España)",
                "Los condicionales: 1º = situaciones reales; 2º = hipotéticas",
                "La voz pasiva en inglés: 'The house WAS BUILT' (ser + participio)",
                "AmE: 'I have gotten' (participio) vs BrE 'I have got' - en AmE ambos existen con distinto sentido",
                "AmE: 'on the weekend' (no 'at the weekend')",
            ],
        },
        "B2": {
            "grammar": [
                "All perfect tenses (present, past, future perfect)",
                "Third conditional and mixed conditionals",
                "Advanced passive constructions",
                "Reported speech (complex)",
                "Phrasal verbs (common)",
                "Inversions (Rarely do I...)",
                "Cleft sentences (It is... that / What... is)",
            ],
            "vocabulary": [
                "Temas sociales y políticos",
                "Ciencia y tecnología",
                "Economía y negocios",
                "Arte y cultura",
                "Expresiones idiomáticas frecuentes",
                "Vocabulario académico",
                "Terminología especializada básica",
            ],
            "example_sentences": [
                "Had I known about this earlier, I would have prepared better.",
                "If only I had studied harder for the exam!",
                "The project is expected to be completed by December.",
                "It is the lack of practice that holds most learners back.",
            ],
            "spanish_tips": [
                "Los phrasal verbs son combinaciones verbo+partícula muy comunes en inglés coloquial",
                "Las inversiones dan énfasis: 'Never have I seen...' es más formal que 'I have never seen...'",
                "El tercer condicional habla de situaciones IMPOSIBLES en el pasado",
                "Ortografía AmE: color/colour, organize/organise, traveled/travelled, center/centre, theater/theatre",
                "Vocabulario AmE: trash/rubbish, subway/underground, cell phone/mobile, downtown/city center",
            ],
        },
        "C1": {
            "grammar": [
                "Advanced modal expressions (would rather, had better, be supposed to)",
                "Subjunctive mood (I suggest that he BE present)",
                "Advanced inversions",
                "Ellipsis and substitution",
                "Complex nominalization",
                "Discourse markers and cohesion devices",
                "Advanced phrasal verbs and prepositional phrases",
            ],
            "vocabulary": [
                "Vocabulario académico y profesional avanzado",
                "Expresiones idiomáticas complejas",
                "Lenguaje literario y retórico",
                "Registro formal e informal",
                "Colocaciones y frases fijas avanzadas",
                "Vocabulario de debates y argumentación",
                "Tecnicismos en áreas de especialización",
            ],
            "example_sentences": [
                "It is high time the government addressed this issue.",
                "No sooner had the meeting started than the power went out.",
                "The findings suggest that further research be conducted.",
                "Not until recently have researchers begun to understand this phenomenon.",
            ],
            "spanish_tips": [
                "El subjuntivo inglés es diferente al español, aparece en expresiones formales y propuestas",
                "El lenguaje académico en inglés prefiere formas nominales (nominalization)",
                "Los discourse markers (however, furthermore, in contrast) son clave en escritura formal",
            ],
        },
        "C2": {
            "grammar": [
                "Full mastery of all tenses and moods",
                "Stylistic use of grammar for emphasis and effect",
                "Advanced rhetoric devices",
                "Nuanced modal usage",
                "Literary and archaic structures",
                "All types of inversion and ellipsis",
                "Pragmatics and register awareness",
            ],
            "vocabulary": [
                "Vocabulario pleno de un hablante nativo culto",
                "Expresiones literarias y poéticas",
                "Argot, modismos regionales y culturales",
                "Humor y juegos de palabras (wordplay, puns)",
                "Vocabulario filosófico y abstracto",
                "Referencias culturales e históricas",
                "Todo el espectro de registros (formal, coloquial, técnico, literario)",
            ],
            "example_sentences": [
                "Were it not for your intervention, this would have spiraled out of control.",
                "Such was the depth of her grief that words seemed wholly inadequate.",
                "Little did they know what fate had in store for them.",
                "The sheer audacity of the proposal took everyone aback.",
            ],
            "spanish_tips": [
                "En C2 se trabaja la conciencia estilística: elegir la estructura más apropiada según el efecto deseado",
                "Los juegos de palabras y el humor requieren un dominio muy profundo de la connotación",
                "La diferencia entre C1 y C2 es la fluidez, precisión y naturalidad, no el conocimiento de más reglas",
            ],
        },
    }
    return content.get(level_code, content["B1"])


# ─────────────────────────────────────────────────────────────
# CEFR level detailed guidelines for the AI tutor
# ─────────────────────────────────────────────────────────────
def get_cefr_level_guidelines(level_code: str) -> str:
    """Returns detailed guidelines for the AI tutor at a specific CEFR level."""
    guidelines: dict[str, str] = {
        "A1": """
            GUÍA PARA NIVEL A1 (PRINCIPIANTE) - AMERICAN ENGLISH:
            - Vocabulario: Solo palabras muy básicas (~500-800 palabras), necesidades inmediatas
            - Gramática: Present simple, artículos básicos, pronombres personales, preguntas simples
            - Estructura de frases: Oraciones cortas y simples
            - Temas: Presentaciones, familia, números, comida, colores
            - Evitar: Pasados, condicionales, formas complejas
            - Para hispanohablantes: Sujeto obligatorio en inglés (orden SVO)
            - AmE desde el principio: 'Hello' / 'Hi', 'apartment', 'mom/dad', 'store', 'movie'
        """,
        "A2": """
            GUÍA PARA NIVEL A2 (ELEMENTAL) - AMERICAN ENGLISH:
            - Vocabulario: ~1500 palabras, expresiones cotidianas americanas
            - Gramática: Past simple, present continuous, going to, can/can't, comparativos
            - Estructura de frases: Oraciones simples coordinadas
            - Temas: Rutinas, compras, viajes, clima, trabajo básico
            - Evitar: Condicionales, perfect tenses, construcciones complejas
            - Para hispanohablantes: Comparar past simple con pretérito indefinido
            - AmE: Introducir vocabulario clave: vacation, fall, gas station, truck, apartment, elevator
        """,
        "B1": """
            GUÍA PARA NIVEL B1 (INTERMEDIO) - AMERICAN ENGLISH:
            - Vocabulario: ~3000 palabras, términos más abstractos
            - Gramática: Present perfect, conditionals 1 y 2, passive voice simple, modals
            - Estructura de frases: Oraciones compuestas, cláusulas relativas básicas
            - Temas: Trabajo, educación, medioambiente, viajes, noticias
            - Para hispanohablantes: Enfatizar present perfect (muy diferente al español)
            - Introducir phrasal verbs comunes y diferencias AmE/BrE de vocabulario
            - AmE: 'I've gotten used to it', 'on the weekend', 'in the hospital', 'math class'
        """,
        "B2": """
            GUÍA PARA NIVEL B2 (INTERMEDIO ALTO) - AMERICAN ENGLISH:
            - Vocabulario: ~5000 palabras, algunos términos especializados
            - Gramática: Todos los perfectos, 3er condicional, inversiones básicas, reported speech
            - Estructura de frases: Oraciones complejas con distintos tipos de cláusulas
            - Temas: Temas sociales, política, ciencia, negocios, arte
            - Para hispanohablantes: Phrasal verbs, modismos, colocaciones americanas
            - AmE: Ortografía (color, organize, traveled, center), contextos (college, zip code, tipping)
            - Preparación para TOEFL iBT 72-94 / IELTS 5.5-6.5
        """,
        "C1": """
            GUÍA PARA NIVEL C1 (AVANZADO) - AMERICAN ENGLISH:
            - Vocabulario: ~8000+ palabras, expresiones idiomáticas americanas, tecnicismos
            - Gramática: Todas las estructuras, subjuntivo inglés, nominalizaciones, inversiones
            - Estructura de frases: Oraciones sofisticadas con cláusulas complejas
            - Temas: Cualquier tema académico, profesional o abstracto
            - Para hispanohablantes: Diferencias de registro, connotación, pragmática americana
            - AmE: Argot culto americano, expresiones coloquiales, referencias culturales de EE.UU.
            - Preparación para TOEFL iBT 95-120 / IELTS 7.0-8.0 / CAE
        """,
        "C2": """
            GUÍA PARA NIVEL C2 (MAESTRÍA) - AMERICAN ENGLISH:
            - Vocabulario: Pleno dominio, lenguaje literario americano, argot culto, referencias culturales de EE.UU.
            - Gramática: Dominio completo con uso estilístico consciente
            - Estructura de frases: Estructuras complejas elegidas por su efecto retórico
            - Temas: Cualquier tema con matices, humor e ironía
            - Para hispanohablantes: Conciencia pragmática plena, registro, estilo y cultura americana
            - Preparación para IELTS 8.5+ / Cambridge CPE
        """,
    }
    return guidelines.get(level_code, guidelines["B1"])


# ─────────────────────────────────────────────────────────────
# Grammar table formatting
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# Time-of-day English greetings
# ─────────────────────────────────────────────────────────────
ENGLISH_GREETINGS: dict[str, str] = {
    "morning": "Good morning! ☀️",
    "afternoon": "Good afternoon! 🌤️",
    "evening": "Good evening! 🌙",
}

# ─────────────────────────────────────────────────────────────
# Future / upcoming features (shown in the welcome UI)
# ─────────────────────────────────────────────────────────────
FUTURE_FEATURES: list[dict] = [
    {
        "title": "🎙️ Práctica de Pronunciación",
        "description": "Practica la pronunciación inglesa con retroalimentación de IA en tiempo real.",
        "detail": (
            "Nuestro sistema de reconocimiento de voz analizará tu pronunciación y te "
            "dará feedback específico sobre sonidos difíciles para hispanohablantes: "
            "la 'th', la diferencia b/v, vocales largas/cortas y la entonación."
        ),
    },
    {
        "title": "📊 Seguimiento de Progreso",
        "description": "Visualiza tu evolución con estadísticas detalladas y recomendaciones personalizadas.",
        "detail": (
            "Seguimiento de vocabulario aprendido, estructuras gramaticales dominadas, "
            "tiempo de práctica y áreas de mejora. Con gráficas de progresión de nivel CEFR "
            "y recomendaciones de estudio personalizadas."
        ),
    },
    {
        "title": "🤝 Conversación con Nativos",
        "description": "Conecta con hablantes nativos de inglés para intercambios de idiomas.",
        "detail": (
            "Sesiones de intercambio lingüístico con nativos de inglés que aprenden español. "
            "Práctica de conversación real con feedback posterior de la IA."
        ),
    },
    {
        "title": "📚 Biblioteca de Contenidos",
        "description": "Accede a textos, podcasts y vídeos clasificados por nivel CEFR.",
        "detail": (
            "Materiales auténticos (artículos de prensa, podcasts, vídeos) clasificados "
            "por nivel CEFR y tema. Con ejercicios de comprensión integrados y "
            "análisis de vocabulario automático."
        ),
    },
    {
        "title": "📱 Modo Móvil y Offline",
        "description": "Aprende donde quieras, incluso sin conexión.",
        "detail": (
            "App móvil con descarga de lecciones para usar sin internet. "
            "Sincronización automática al recuperar la conexión. "
            "Notificaciones de repaso con spaced repetition."
        ),
    },
    {
        "title": "🎮 Gamificación",
        "description": "Aprende inglés con retos diarios, rachas y recompensas.",
        "detail": (
            "Sistema de puntos, medallas y racha diaria para mantener la motivación. "
            "Retos semanales adaptados a tu nivel CEFR. "
            "Ranking opcional con otros estudiantes hispanohablantes."
        ),
    },
]


def format_grammar_table(headers: list[str], rows: list[list[str]], level_code: str | None = None) -> str:
    """Creates an HTML table for grammar explanations."""
    header_color = get_level_color(level_code) if level_code else "#0066FF"
    html = f'<table class="grammar-table" style="border-top:3px solid {header_color};">'
    html += f'<thead><tr style="background-color:{header_color};">'
    for h in headers:
        html += f"<th>{h}</th>"
    html += "</tr></thead><tbody>"
    for row in rows:
        html += "<tr>"
        for cell in row:
            html += f"<td>{cell}</td>"
        html += "</tr>"
    html += "</tbody></table>"
    return html
