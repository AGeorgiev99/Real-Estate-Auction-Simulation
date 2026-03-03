import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")


# Paths
DATA_DIR = BASE_DIR / "data"
PROPERTIES_DIR = DATA_DIR / "properties"
CHROMA_DIR = BASE_DIR / "chroma_db"


# LLM configuration (Ollama + Llama 3.2)
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.2")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))


# RAG / retrieval configuration
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
)
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME", "real_estate_properties"
)


# Chunking configuration
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "800"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))


def ensure_directories() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    PROPERTIES_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
