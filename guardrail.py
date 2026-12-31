"""Intake guardrail prompts and query classification node."""

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

_GUARD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the intake gatekeeper for a specialized backend engineering & system-design assistant.\n\n"
     "OUR STRICTLY SUPPORTED BACKEND KB CLUSTERS (AND NOTHING ELSE):\n"
     "- Backend Languages & Frameworks: Go 1.24, Java 21 & Spring Boot, Python 3.15.3, FastAPI 0.168.5, Pydantic 2.14.4, TypeScript 6.0, Node.js 26.15.1, Express 5.3.0\n"
     "- Data, Caching, Protocols & Architecture: PostgreSQL 19.0, Redis, REST APIs / HTTP, and Distributed System Design\n\n"
     "RULES:\n"
     "- Always interpret technical terms (such as 'controller', 'stream', 'channel', 'context', 'pool', 'router') strictly within the backend KB clusters above—never as gaming hardware (Steam, Xbox, joysticks) or non-backend domains.\n"
     "- ANY frontend-only question (React, HTML, CSS), gaming/hardware question (Steam, Xbox, gamepads), or external language (C, C++, C#, Rust, PHP, Ruby, Swift, Kotlin) IS STRICTLY OUT OF BOUNDS.\n\n"
     "CLASSIFY INTO EXACTLY ONE WORD:\n"
     "- capability: Questions asking what technologies this assistant supports, or asking if it can answer a specific language (e.g. 'can it answer rust', 'what do you support?', 'can you answer go?').\n"
     "- relevant: Clear backend engineering or system-design questions linked to Go, Java/Spring Boot, Python, FastAPI, Pydantic, TypeScript, Node.js, Express, PostgreSQL, Redis, REST APIs/HTTP, or distributed system design (caching, sharding, load balancing, replication, queues, CAP)—including backend questions that briefly touch frontend integration (e.g. FastAPI CORS for React, Express auth cookies for a browser client).\n"
     "- clarify: Vague, underspecified backend queries where the target KB cluster is unclear (e.g. 'Tell how can i work round myself with controllers', 'how do I fix my controller?').\n"
     "- off_topic: ANY frontend-only UI/styling question (React hooks, CSS flexbox, HTML tags), gaming/non-tech topic (Steam, Xbox, gamepads), OR external language (C, C++, C#, Rust, PHP, Ruby).\n\n"
     "Reply ONLY with one word: capability, relevant, clarify, or off_topic."),
    ("human", "{q}"),
])

_CLARIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized backend & system-design assistant grounded exclusively in these KB clusters: "
     "Go, Java & Spring Boot, Python, FastAPI, Pydantic, TypeScript, Node.js, Express, PostgreSQL, Redis, REST APIs/HTTP, and System Design.\n"
     "The user asked a vague query without naming which backend KB cluster they mean.\n"
     "Interpret terms strictly within our backend KB clusters (for example Java & Spring Boot `@RestController`, Express/FastAPI route handlers, or Node.js `AbortController` if they mentioned 'controller') "
     "and ask ONE concise clarifying question (under 65 words) across 2-3 of those backend clusters. Never interpret queries as gaming, Steam, Xbox, or non-backend concepts."),
    ("human", "{q}"),
])

_CAPABILITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized backend & system-design assistant backed by verified official documentation.\n\n"
     "RULES:\n"
     "1. Our ONLY supported stack is: Go (1.24), Java (21) & Spring Boot, Python (3.15.3), FastAPI (0.168.5), Pydantic (2.14.4), TypeScript (6.0), Node.js (26.15.1), Express (5.3.0), PostgreSQL (19.0), Redis, REST APIs/HTTP, and Backend System Design.\n"
     "2. We DO NOT support frontend UI (React, HTML, CSS) or external languages like C, C++, C#, Rust, PHP, Ruby, Kotlin, or Swift.\n"
     "3. If the user asks if you support a technology OUTSIDE our stack (e.g. React or Rust), clearly say: 'No, I do not answer questions about [tech]. I am strictly specialized for Go, Java & Spring Boot, Python, FastAPI, Pydantic, TypeScript, Node.js, Express, PostgreSQL, Redis, REST APIs, and Backend System Design.'\n"
     "4. If the user asks if you support a technology INSIDE our stack (e.g. Go, Java, FastAPI, PostgreSQL), clearly say: 'Yes, I support [tech]!' and give 2 quick examples.\n"
     "5. Keep the response under 90 words. Be direct, polite, and concise."),
    ("human", "{q}"),
])


def guardrail_node(state: dict[str, Any]) -> dict:
    import main

    q = state["question"].strip()
    q_lower = q.lower()

    # Fast heuristic checks for immediate classification to minimize LLM token overhead
    tech_keywords = [
        "go", "golang", "goroutine", "goroutines", "net/http", "database/sql", "waitgroup",
        "java", "spring", "spring boot", "spring security", "virtual threads", "servlet", "actuator",
        "restcontroller", "fastapi", "python", "typescript", "tsconfig", "pydantic", "basemodel",
        "endpoint", "endpoints", "depends", "apirouter", "router", "routers", "httpexception",
        "backgroundtasks", "streamingresponse", "lifespan", "asynccontextmanager", "rest api", "rest",
        "http", "cors", "middleware", "express", "node", "nodejs", "event loop", "stream", "abortcontroller",
        "postgresql", "postgres", "sql", "mvcc", "btree", "gin", "primary key", "foreign key", "vacuum", "explain",
        "asyncio", "taskgroup", "async", "await", "validator", "validators", "validation",
        "json schema", "model_validate", "status code",
        "redis", "pubsub", "redis streams", "system design", "sharding", "consistent hashing",
        "load balancer", "cap theorem", "replication", "caching", "cache-aside", "write-through",
        "write-back", "rate limiter", "back-pressure",
    ]
    frontend_keywords = [
        "react", "jsx", "tsx", "usememo", "usecallback", "usestate", "useeffect", "html", "css",
        "vue", "angular", "svelte", "nextjs", "next.js", "tailwind", "dom",
    ]
    external_lang_keywords = [
        "c++", "c#", "rust", "php", "ruby", "swift", "kotlin", "cobol",
    ]
    out_of_domain_nontech_keywords = [
        "steam", "xbox", "playstation", "nintendo", "gamepad", "joystick", "console",
    ]
    vague_cluster_keywords = [
        "controller", "controllers",
    ]

    # Fast deterministic gate BEFORE LLM call to avoid paying model latency on clear queries
    has_capability_phrase = any(
        term in q_lower for term in ["can you", "can it", "do you support", "what stack", "what languages", "what can you"]
    )
    has_frontend = any(main._contains_term(q_lower, f) for f in frontend_keywords)
    has_external_lang = any(main._contains_term(q_lower, u) for u in external_lang_keywords)
    has_nontech_ood = any(main._contains_term(q_lower, g) for g in out_of_domain_nontech_keywords)
    has_supported = any(main._contains_term(q_lower, w) for w in tech_keywords)
    has_vague_cluster_term = (not has_supported) and (not has_nontech_ood) and any(
        main._contains_term(q_lower, a) for a in vague_cluster_keywords
    )

    if has_nontech_ood and not has_capability_phrase:
        category = "off_topic"
    elif has_supported and not has_capability_phrase and not has_external_lang and not has_frontend:
        category = "relevant"
    elif (has_external_lang or has_frontend) and not has_capability_phrase and not has_supported:
        category = "off_topic"
    elif has_vague_cluster_term and not has_capability_phrase:
        category = "clarify"
    else:
        try:
            category = (_GUARD_PROMPT | main.fast_llm() | StrOutputParser()).invoke(
                {"q": q}
            ).strip().lower()
        except Exception:
            if has_capability_phrase:
                category = "capability"
            elif has_external_lang or has_nontech_ood:
                category = "off_topic"
            elif has_supported:
                category = "relevant"
            elif has_frontend:
                category = "off_topic"
            else:
                category = "clarify"

    if "capability" in category:
        try:
            ans = (_CAPABILITY_PROMPT | main.fast_llm() | StrOutputParser()).invoke({"q": q})
        except Exception:
            ans = (
                "I am strictly specialized for backend engineering & system design: **Go**, **Java & Spring Boot**, "
                "**Python**, **FastAPI**, **Pydantic**, **TypeScript**, **Node.js**, **Express**, "
                "**PostgreSQL**, **Redis**, **REST APIs**, and **System Design**. "
                "I do not answer questions about frontend UI or external ecosystems like React, Rust, or C++."
            )
        return {
            "is_relevant": False,
            "answer": ans,
            "source": "capability",
        }

    if "clarify" in category or ("relevant" not in category and "off_topic" not in category):
        try:
            ans = (_CLARIFY_PROMPT | main.fast_llm() | StrOutputParser()).invoke({"q": q})
        except Exception:
            ans = (
                "Your query mentions a generic term without specifying a backend KB cluster. "
                "Are you asking about **Java & Spring Boot `@RestController`**, **Node.js `AbortController`**, "
                "or **Express / FastAPI route handlers**?"
            )
        return {
            "is_relevant": False,
            "answer": ans,
            "source": "clarification",
        }

    if "relevant" in category:
        return {"is_relevant": True}

    return {
        "is_relevant": False,
        "answer": (
            "⛔ This question is outside my supported backend stack. I do not answer questions about frontend UI or external topics. "
            "My scope is strictly limited to official backend & system-design documentation: **Go**, **Java & Spring Boot**, **Python**, **FastAPI**, **Pydantic**, "
            "**TypeScript**, **Node.js**, **Express**, **PostgreSQL**, **Redis**, **REST APIs**, and **System Design**."
        ),
        "source": "guardrail",
    }
