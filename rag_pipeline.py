from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    EMBEDDING_MODEL_NAME,
    PROPERTIES_DIR,
    ensure_directories,
)


_EMBEDDING_MODEL: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


def init_chroma_client() -> chromadb.Client:
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(client: chromadb.Client | None = None):
    if client is None:
        client = init_chroma_client()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def parse_header_and_body(
    text: str,
) -> Tuple[Dict[str, Any], str]:
    parts = re.split(r"\n##\s+", text, maxsplit=1)
    header_block = parts[0]
    body = parts[1] if len(parts) > 1 else ""

    metadata: Dict[str, Any] = {}
    for line in header_block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue

        if key.lower() == "price":
            # Expect formats like "118000 EUR"
            num = re.findall(r"\d+", value.replace(",", ""))
            if num:
                metadata["price_eur"] = int(num[0])
            metadata["price_raw"] = value
        elif key.lower() == "size":
            num = re.findall(r"\d+", value.replace(",", ""))
            if num:
                metadata["size_sqm"] = int(num[0])
            metadata["size_raw"] = value
        elif key.lower() == "rooms":
            num = re.findall(r"\d+", value)
            if num:
                metadata["rooms"] = int(num[0])
        elif key.lower() == "location":
            metadata["location"] = value
        elif key.lower() == "propertytype":
            metadata["property_type"] = value
        elif key.lower() == "floor":
            metadata["floor"] = value
        elif key.lower() == "features":
            metadata["features"] = [f.strip() for f in value.split(",")]
        elif key.lower() == "condition":
            metadata["condition"] = value
        elif key.lower() == "transport":
            metadata["transport"] = value

    return metadata, body


def split_into_chunks(text: str) -> List[str]:
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= CHUNK_MAX_CHARS:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current.strip())
            if len(para) <= CHUNK_MAX_CHARS:
                current = para
            else:
                start = 0
                while start < len(para):
                    end = min(start + CHUNK_MAX_CHARS, len(para))
                    chunk = para[start:end]
                    chunks.append(chunk.strip())
                    start = max(end - CHUNK_OVERLAP_CHARS, end)
                current = ""

    if current:
        chunks.append(current.strip())

    # apply overlap across chunks
    final_chunks: List[str] = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            final_chunks.append(chunk)
        else:
            prev = final_chunks[-1]
            overlap = prev[-CHUNK_OVERLAP_CHARS:]
            merged = (overlap + "\n\n" + chunk).strip()
            final_chunks.append(merged)
    return final_chunks or [text.strip()]


@dataclass
class ChunkRecord:
    chunk_id: str
    property_id: str
    text: str
    metadata: Dict[str, Any]


def load_property_docs() -> List[Tuple[str, str]]:
    docs: List[Tuple[str, str]] = []
    for path in sorted(PROPERTIES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        property_id = path.stem
        docs.append((property_id, text))
    return docs


def build_chunks_for_doc(
    property_id: str,
    text: str,
) -> List[ChunkRecord]:
    metadata_from_header, body = parse_header_and_body(text)

    # Reconstruct sections with headings so chunks know which part they come from
    sections = re.split(r"\n(##\s+.+)\n", body)
    # sections pattern yields: ["", "## Description", "text...", "## Inspection", "text...", ...]
    combined_sections: List[Tuple[str, str]] = []
    if sections:
        it = iter(sections)
        first = next(it)
        if first.strip():
            combined_sections.append(("Intro", first))
        for heading, content in zip(it, it):
            heading_clean = heading.strip("# ").strip()
            combined_sections.append((heading_clean, content))

    if not combined_sections:
        combined_sections.append(("Body", body))

    chunks: List[ChunkRecord] = []
    for section_name, section_text in combined_sections:
        for idx, chunk_text in enumerate(split_into_chunks(section_text)):
            chunk_id = f"{property_id}::${section_name}::{idx}"
            meta = {
                "property_id": property_id,
                "section": section_name,
                **metadata_from_header,
            }
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    property_id=property_id,
                    text=chunk_text,
                    metadata=meta,
                )
            )
    return chunks


def ingest_documents() -> None:
    ensure_directories()
    docs = load_property_docs()
    if not docs:
        raise RuntimeError(
            "No property documents found. "
            "Run data_generate_properties.py first."
        )

    client = init_chroma_client()
    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
    except Exception:
        # If the collection does not exist yet, ignore.
        pass
    collection = get_collection(client)
    model = get_embedding_model()

    all_chunk_ids: List[str] = []
    all_texts: List[str] = []
    all_metadatas: List[Dict[str, Any]] = []

    for property_id, text in tqdm(docs, desc="Building chunks"):
        chunks = build_chunks_for_doc(property_id, text)
        for chunk in chunks:
            all_chunk_ids.append(chunk.chunk_id)
            all_texts.append(chunk.text)
            all_metadatas.append(chunk.metadata)

    embeddings = model.encode(all_texts, show_progress_bar=True)

    collection.add(
        ids=all_chunk_ids,
        embeddings=embeddings.tolist(),
        metadatas=all_metadatas,
        documents=all_texts,
    )


def retrieve_relevant_chunks(
    query: str,
    k: int = 8,
) -> List[Dict[str, Any]]:
    model = get_embedding_model()
    client = init_chroma_client()
    collection = get_collection(client)

    query_emb = model.encode([query])
    result = collection.query(
        query_embeddings=query_emb.tolist(),
        n_results=k,
        include=["metadatas", "documents", "distances"],
    )

    items: List[Dict[str, Any]] = []
    docs = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metadatas, distances):
        items.append(
            {
                "text": doc,
                "metadata": meta,
                "score": dist,
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG pipeline over property documents (ingestion & test retrieval)."
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest property documents into ChromaDB.",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Run a sample retrieval query.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of chunks to retrieve when using --query.",
    )
    args = parser.parse_args()

    if args.ingest:
        ingest_documents()

    if args.query:
        results = retrieve_relevant_chunks(args.query, k=args.top_k)
        for item in results:
            meta = item["metadata"]
            print(
                f"- {meta.get('property_id')} | "
                f"{meta.get('location')} | "
                f"{meta.get('price_raw', meta.get('price_eur'))}"
            )
            print(item["text"][:300].replace("\n", " ") + "...")
            print()


if __name__ == "__main__":
    main()
