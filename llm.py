from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import ollama

from config import LLM_MODEL_NAME, LLM_TEMPERATURE


RoleMessage = Dict[str, str]


@dataclass
class OllamaClient:
    model: str = LLM_MODEL_NAME
    temperature: float = LLM_TEMPERATURE

    def chat(self, messages: List[RoleMessage]) -> str:
        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={"temperature": self.temperature},
        )
        message = response.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):  # defensive
            raise RuntimeError("Unexpected response format from Ollama.")
        return content


def format_rag_prompt(context: str, user_query: str) -> List[RoleMessage]:
    system = (
        "You are an AI assistant helping users search for real estate properties. "
        "Use ONLY the provided property context to answer. "
        "Return a concise list of the best matching properties and explain briefly "
        "why each one matches the user's criteria (location, price, size, features). "
        "If the context does not contain a good match, say so clearly."
    )

    user = (
        "PROPERTY CONTEXT:\n"
        f"{context}\n\n"
        "USER QUERY:\n"
        f"{user_query}\n"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
