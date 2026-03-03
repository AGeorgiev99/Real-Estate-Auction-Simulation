## Real Estate Auction Simulation

This repository contains my solution to the **“Real Estate Auction Simulation”** technical assessment. The idea is to:

- Generate a small but realistic corpus of property listings.
- Build a retrieval‑augmented search over those listings.
- Simulate a simple auction where several buyers compete for properties based on their preferences and budgets.

The implementation is written in **Python**, uses **Ollama** with **Llama 3.2** as the language model, and relies on **ChromaDB** for vector search.

### What is implemented

- **M1 – Data pipeline**
  - Synthetic property documents (25+) as Markdown files under `data/properties/`.
  - Each file contains both structured fields (location, price, size, rooms, etc.) and unstructured text (description, inspection notes, nearby amenities).
- **M2 – RAG pipeline**
  - A small indexing pipeline that:
    - Loads the Markdown documents.
    - Parses headers into structured metadata.
    - Splits the body into overlapping chunks.
    - Stores embeddings and metadata in ChromaDB.
  - A retrieval function used by the rest of the system.
- **M3 – Property search chatbot**
  - A CLI chatbot that:
    - Accepts natural‑language property requirements.
    - Uses the RAG pipeline to pull relevant chunks.
    - Asks the model to propose matching properties and briefly explain why they match.
    - Supports basic follow‑up questions by including recent history in the retrieval query.
- **Should – Buyer agents and auction orchestrator**
  - Several buyer agents with preferences, budgets and bidding strategies.
  - A small auction engine that:
    - Runs multiple bidding rounds.
    - Validates bids against budgets and current prices.
    - Decides a winner and logs the full bidding history.
  - A JSON config file for controlling the simulation.

### Project structure

- `config.py` – paths, model name, chunking and Chroma settings.
- `llm.py` – Ollama client and helper for building the RAG prompt.
- `data_generate_properties.py` – generates synthetic property data into `data/properties/`.
- `rag_pipeline.py` – document loading, header parsing, chunking, embedding and retrieval.
- `chatbot.py` – CLI chatbot for interactive property search.
- `agents.py` – buyer agent definitions, preferences and bidding logic.
- `auction.py` – auction orchestration and logging.
- `auction_config.json` – configuration for agents and simulation settings.
- `ARCHITECTURE.md` – more detailed description of the design.
- `requirements.txt` – Python dependencies.

### 1. Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. LLM setup (Ollama + Llama 3.2)

1. Install Ollama from the official site.
2. Pull the Llama 3.2 model, for example:

```bash
ollama pull llama3.2
```

3. Make sure the Ollama daemon is running (the `ollama` command should work).

The code uses the `ollama` Python package and talks to the local daemon; no manual HTTP calls are needed.

You can override the default model name in a `.env` file:

```bash
LLM_MODEL_NAME=llama3.2
```

### 3. Data generation (M1)

Generate synthetic property listings as Markdown files in `data/properties/`:

```bash
python data_generate_properties.py --count 30
```

Each property file has:

- A header with fields like `Location`, `Price`, `Size`, `Rooms`, `PropertyType`, `Features`, etc.
- Sections such as `## Description`, `## Inspection Notes` and `## Nearby Amenities` with short, natural‑language text.

The header makes metadata extraction easy, and the sections provide enough free text for retrieval to be meaningful.

### 4. Build the ChromaDB index (M2)

Index the generated properties:

```bash
python rag_pipeline.py --ingest
```

You can also test retrieval directly:

```bash
python rag_pipeline.py --query "2-bedroom apartment in Sofia near metro up to 120000 EUR" --top_k 5
```

This prints the best‑matching chunks along with basic metadata so you can sanity‑check the results.

### 5. Property search chatbot (M3)

Start the CLI chatbot:

```bash
python chatbot.py
```

Example flow:

- You: `I'm looking for a 2-bedroom apartment in Sofia, budget up to 120000 EUR, close to a metro station.`
- Bot: Suggests a small set of properties with a short explanation for each suggestion.
- You: `What about something with a larger terrace?`
- Bot: Re‑runs retrieval with the updated query and adjusts the suggestions.

Internally the chatbot:

- Uses the RAG pipeline to build a property‑level context.
- Calls the LLM via `OllamaClient`.
- Keeps a light conversation history to support follow‑up questions.

### 6. Auction simulation (Should requirements)

Run a configurable multi‑agent auction over a subset of properties:

```bash
python auction.py
```

The simulation is configured via `auction_config.json`:

- **`max_properties`** – how many properties to auction.
- **`agents`** – list of buyer agents, each with:
  - A name and budget.
  - A bidding strategy (`aggressive`, `conservative`, `analytical`).
  - Preferences for city, size, rooms, property type and features.

Each agent evaluates properties and produces a structured `BidDecision` (using Pydantic) that contains:

- A match score in \[0, 1].
- Whether it wants to bid.
- The amount it wants to bid, if any.

The orchestrator:

- Loads agents from the config file (or uses defaults).
- Selects a subset of properties from the generated dataset.
- Runs bidding rounds until all agents pass.
- Prints the complete bidding history and the final winner per property.
- Stores a JSON log of the run under `data/auction_logs/`.

### 7. Key decisions and possible next steps

- I kept the property format semi‑structured (header + sections) so:
  - Metadata can be parsed reliably.
  - The text is still rich enough for embeddings to work well.
- The RAG pipeline is intentionally small and self‑contained so it is easy to understand and debug.
- Agents use simple rule‑based scoring, which keeps behaviour explainable and predictable.

