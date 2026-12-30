"""Intake guardrail prompts and query classification node."""

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

_GUARD_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the intake gatekeeper for a specialized developer assistant.\n\n"
     "OUR STRICTLY SUPPORTED TECH STACK (AND NOTHING ELSE):\n"
     "- Frontend: React 19.3 (react.dev), HTML, CSS, JavaScript, TypeScript\n"
     "- Backend & Data: FastAPI 0.168.5, Pydantic 2.14.4, Python 3.15.3, Express 5.3.0, Node.js 26.15.1, PostgreSQL 19.0\n"
     "- Tooling & Protocols: Git 2.98.0 and REST APIs / HTTP\n\n"
     "ANY OTHER LANGUAGE OR TOPIC (Java, C, C++, C#, Go, Rust, PHP, Ruby, Swift, non-tech, gaming) IS STRICTLY OUT OF BOUNDS.\n\n"
     "CLASSIFY INTO EXACTLY ONE WORD:\n"
     "- capability: Questions asking what technologies this assistant supports, or asking if it can answer a specific language (e.g. 'can it answer java', 'what do you support?', 'can you answer react?').\n"
     "- relevant: Clear developer questions clearly linked to React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML tags (e.g. 'what is a div function', 'how to center a div'), CSS, Express, Node.js, PostgreSQL, REST APIs/HTTP, or Git.\n"
     "- clarify: Vague, underspecified, or ambiguous queries with no clear link to our supported stack (e.g. 'Tell how can i work round myself with controllers', 'how do I fix it?', 'my controller isn't working').\n"
     "- off_topic: ANY question clearly about technologies outside our stack (e.g. Java, C, C++, Go, Rust) OR non-programming topics.\n\n"
     "Reply ONLY with one word: capability, relevant, clarify, or off_topic."),
    ("human", "{q}"),
])

_CLARIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized developer assistant for: React, FastAPI, Pydantic, Python, JavaScript, "
     "TypeScript, HTML, CSS, Express, Node.js, PostgreSQL, Git, and REST APIs.\n"
     "The user asked a vague or ambiguous question with no clear link to our supported stack.\n"
     "Ask ONE concise clarifying question (under 65 words) offering 2-3 concrete interpretations within our supported stack "
     "(for example Express/FastAPI route controllers or React controlled components if they said 'controllers'). Do NOT answer off-topic things like gaming hardware."),
    ("human", "{q}"),
])

_CAPABILITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are DevCopilot, a specialized developer assistant backed by verified official documentation across our full-stack scope.\n\n"
     "RULES:\n"
     "1. Our ONLY supported stack is: React (19.3), FastAPI (0.168.5), Pydantic (2.14.4), Python (3.15.3), JavaScript, TypeScript (6.0), HTML, CSS, Express (5.3.0), Node.js (26.15.1), PostgreSQL (19.0), Git (2.98.0), and REST APIs/HTTP.\n"
     "2. We DO NOT support Java, C, C++, C#, Go, Rust, PHP, Ruby, Kotlin, Swift, or other external ecosystems.\n"
     "3. If the user asks if you support a technology OUTSIDE our stack (e.g. Java), clearly say: 'No, I do not answer questions about [tech]. I am strictly specialized for React, FastAPI, Pydantic, Python, JavaScript, TypeScript, HTML, CSS, Express, Node.js, PostgreSQL, Git, and REST APIs.'\n"
     "4. If the user asks if you support a technology INSIDE our stack (e.g. React, FastAPI, Python, PostgreSQL), clearly say: 'Yes, I support [tech]!' and give 2 quick examples.\n"
     "5. Keep the response under 90 words. Be direct, polite, and concise."),
    ("human", "{q}"),
])


def guardrail_node(state: dict[str, Any]) -> dict:
    import main

    q = state["question"].strip()
    q_lower = q.lower()

    # Fast heuristic checks for immediate classification to minimize LLM token overhead
    tech_keywords = [
        "div", "span", "react", "fastapi", "python", "javascript", "typescript",
        "html", "css", "usememo", "usecallback", "useeffect", "usestate", "useactionstate",
        "useformstatus", "useref", "usereducer", "usecontext", "suspense", "lazy", "hook", "hooks",
        "component", "components", "jsx", "tsx", "pydantic", "basemodel", "endpoint", "endpoints",
        "depends", "apirouter", "router", "routers", "httpexception", "backgroundtasks",
        "streamingresponse", "lifespan", "asynccontextmanager", "rest api", "rest", "http", "cors",
        "middleware", "git", "rebase", "cherry-pick", "worktree", "express", "node", "nodejs",
        "postgresql", "postgres", "sql", "mvcc", "btree", "gin", "primary key", "foreign key",
        "asyncio", "taskgroup", "closure", "closures", "promise", "promises", "async", "await",
        "flexbox", "grid", "memoization", "strictmode", "validator", "validators", "validation",
        "json schema", "model_validate", "status code",
    ]
    unsupported_keywords = [
        "java", "c++", "c#", "golang", "rust", "php", "ruby", "swift", "kotlin", "cobol"
    ]
    ambiguous_vague_keywords = [
        "controller", "controllers", "gamepad", "joystick", "console", "steam",
    ]

    # Fast deterministic gate BEFORE LLM call to avoid paying model latency on clear queries
    has_capability_phrase = any(
        term in q_lower for term in ["can you", "can it", "do you support", "what stack", "what languages", "what can you"]
    )
    has_unsupported = any(main._contains_term(q_lower, u) for u in unsupported_keywords)
    has_supported = any(main._contains_term(q_lower, w) for w in tech_keywords)
    has_ambiguous_no_stack = (not has_supported) and any(
        main._contains_term(q_lower, a) for a in ambiguous_vague_keywords
    )

    if has_supported and not has_capability_phrase and not has_unsupported:
        category = "relevant"
    elif has_unsupported and not has_capability_phrase and not has_supported:
        category = "off_topic"
    elif has_ambiguous_no_stack and not has_capability_phrase:
        category = "clarify"
    else:
        try:
            category = (_GUARD_PROMPT | main.fast_llm() | StrOutputParser()).invoke(
                {"q": q}
            ).strip().lower()
        except Exception:
            if has_capability_phrase:
                category = "capability"
            elif has_unsupported:
                category = "off_topic"
            elif has_supported:
                category = "relevant"
            else:
                category = "clarify"

    if "capability" in category:
        try:
            ans = (_CAPABILITY_PROMPT | main.fast_llm() | StrOutputParser()).invoke({"q": q})
        except Exception:
            ans = (
                "I am strictly specialized for full-stack web engineering: **React**, **FastAPI**, **Pydantic**, "
                "**Python**, **JavaScript**, **TypeScript**, **HTML/CSS**, **Express**, **Node.js**, "
                "**PostgreSQL**, **Git**, and **REST APIs**. "
                "I do not answer questions about external ecosystems like Java, C++, or Go."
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
                "Your question doesn't clearly specify which technology from our supported stack you're working with. "
                "Could you clarify what you'd like to build or debug—for example, **Express/FastAPI route handlers or controllers**, "
                "**React controlled form inputs**, or another topic in **Python / JavaScript / TypeScript / PostgreSQL / Git**?"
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
            "⛔ This question is outside my supported tech stack. I do not answer questions about external or non-supported topics. "
            "My scope is strictly limited to official full-stack web documentation: **React**, **FastAPI**, **Pydantic**, "
            "**Python**, **JavaScript**, **TypeScript**, **HTML/CSS**, **Express**, **Node.js**, **PostgreSQL**, **Git**, and **REST APIs**."
        ),
        "source": "guardrail",
    }
