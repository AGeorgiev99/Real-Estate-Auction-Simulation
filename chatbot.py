from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from llm import OllamaClient, format_rag_prompt
from rag_pipeline import retrieve_relevant_chunks


def build_context_from_chunks(
    chunks: List[Dict],
    max_properties: int = 5,
) -> str:
    grouped: Dict[str, Dict[str, any]] = {}
    texts_by_property: Dict[str, List[str]] = defaultdict(list)

    for item in chunks:
        meta = item.get("metadata") or {}
        pid = meta.get("property_id", "UNKNOWN")
        if pid not in grouped:
            grouped[pid] = meta
        texts_by_property[pid].append(item.get("text", ""))

    context_parts: List[str] = []
    for idx, (pid, meta) in enumerate(grouped.items()):
        if idx >= max_properties:
            break
        header = (
            f"Property {pid} | "
            f"{meta.get('location', '')} | "
            f"Price: {meta.get('price_raw', meta.get('price_eur', 'N/A'))} | "
            f"Size: {meta.get('size_raw', meta.get('size_sqm', 'N/A'))} | "
            f"Rooms: {meta.get('rooms', 'N/A')} | "
            f"Type: {meta.get('property_type', 'N/A')}"
        )
        body_snippet = "\n".join(texts_by_property[pid][:2])
        context_parts.append(f"---\n{header}\n\n{body_snippet}\n")

    return "\n".join(context_parts)


def run_chatbot() -> None:
    client = OllamaClient()
    print("Real Estate Property Search Chatbot")
    print("Type your requirements in natural language.")
    print("Type 'exit' or 'quit' to stop.\n")

    conversation_history: List[str] = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if not user_input:
            continue

        # Build retrieval query using current and previous user messages
        history_snippet = "\n".join(conversation_history[-3:])
        retrieval_query = (
            history_snippet + "\n" + user_input if history_snippet else user_input
        )
        chunks = retrieve_relevant_chunks(retrieval_query, k=10)
        if not chunks:
            print(
                "Bot: I couldn't find matching properties in the database. "
                "Please try rephrasing your criteria."
            )
            conversation_history.append(user_input)
            continue

        context = build_context_from_chunks(chunks, max_properties=5)
        messages = format_rag_prompt(context=context, user_query=user_input)
        answer = client.chat(messages)
        print(f"Bot: {answer}\n")

        conversation_history.append(user_input)
        conversation_history.append(answer)


if __name__ == "__main__":
    run_chatbot()
