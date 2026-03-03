## Architecture – Real Estate Auction Simulation

### Goals

The project models a small real-estate search and auction platform. It has three main pieces:

- **Data pipeline (M1)** – create and store realistic property descriptions in an unstructured but consistent format.
- **RAG pipeline (M2)** – index those descriptions so they can be searched with natural-language queries.
- **Interaction layer (M3 + Should)** – a CLI chatbot for property search and a multi‑agent auction simulator.

The code is intentionally modular:

- All configuration is in one place.
- The LLM client is a thin wrapper around Ollama.
- The RAG pipeline is reusable from both the chatbot and the auction code.

### Configuration and shared utilities

#### `config.py`

- Defines paths for `data/`, `data/properties/`, and `chroma_db/`.
- Holds settings for:
  - LLM model name and parameters.
  - Embedding model name.
  - Chroma collection name.
  - Chunk size and overlap for document splitting.
- Provides a small helper to make sure the expected folders exist.

#### `llm.py`

- `OllamaClient` wraps the `ollama` Python package and exposes a simple `chat(messages)` method.
- `format_rag_prompt` builds a prompt that:
  - Injects the retrieved property context.
  - Includes the user query.
  - Asks the model to return a short list of candidate properties and explain why they match.

This keeps all LLM-related logic in one module and makes it easy to change models later.

### Data pipeline (M1)

#### `data_generate_properties.py`

This script generates synthetic property listings and writes them as Markdown files under `data/properties/`. Each file represents a single property and follows the same structure:

- A header with key–value pairs such as:
  - `Location`, `Price`, `Size`, `Rooms`, `PropertyType`, `Floor`, `Features`, `Condition`, `Transport`.
- Three main sections:
  - `## Description` – high‑level overview of the property and neighbourhood.
  - `## Inspection Notes` – short bullet list of interior, building and legal notes.
  - `## Nearby Amenities` – brief notes on transport, parks, schools and shops.

The goal is to keep the documents unstructured enough for RAG to be meaningful, but regular enough that the pipeline can reliably extract metadata from the header.

### RAG pipeline (M2)

#### `rag_pipeline.py`

This module is responsible for indexing and querying the property corpus.

- **Document loading**
  - Reads all Markdown files from `data/properties/`.
  - Associates each file with a `property_id` derived from its filename.
- **Header parsing**
  - `parse_header_and_body` splits the file into:
    - A header block used to build structured metadata (price, size, rooms, location, features, etc.).
    - The remaining body text (all sections).
- **Chunking**
  - Splits the body into semantic sections based on markdown headings.
  - Further splits each section into overlapping character‑based chunks using `CHUNK_MAX_CHARS` and `CHUNK_OVERLAP_CHARS`.
  - Records, for each chunk:
    - Its `property_id`.
    - The originating section name.
    - The parsed header metadata.
- **Embeddings and storage**
  - Uses a Sentence‑Transformers model (configured via `EMBEDDING_MODEL_NAME`) to embed each chunk.
  - Stores the embeddings, texts and metadata in a persistent ChromaDB collection under `chroma_db/`.
- **Retrieval**
  - `retrieve_relevant_chunks(query, k)`:
    - Embeds the query.
    - Asks ChromaDB for the top‑k similar chunks.
    - Returns a list of dicts with `text`, `metadata` and a distance score.

The same retrieval function is used by the chatbot and can be reused by agents if needed.

### Property search chatbot (M3)

#### `chatbot.py`

The chatbot is a simple CLI loop built on top of the RAG pipeline and the LLM client.

For each user turn:

1. It combines the current question with a small window of recent user messages.
2. It calls `retrieve_relevant_chunks` to get candidate property chunks.
3. It groups these chunks by `property_id` and builds a compact context per property, including:
   - Basic fields (location, price, size, rooms, type).
   - A couple of short text snippets.
4. It passes this context and the original question into `format_rag_prompt` and calls `OllamaClient.chat`.
5. It prints the model’s answer and appends both the question and answer to a light‑weight history.

This satisfies the main requirements for M3:

- Natural language input.
- Retrieval‑augmented responses.
- Short explanations of why properties match the criteria.
- Basic support for follow‑up questions using recent conversation text in the retrieval query.

### Buyer agents (S1)

#### `agents.py`

This module defines the data structures and logic for buyer agents:

- `BuyerPreferences` captures:
  - Target cities.
  - Minimum size and room count.
  - Maximum price.
  - Preferred property types and features.
- `BuyerAgent` exposes two main methods:
  - `score_property(metadata)` – rule‑based scoring in \[0, 1] based on how well the property’s metadata fits the agent’s preferences and budget.
  - `decide_bid(current_price, metadata)` – uses the score, a simple internal valuation and the agent’s strategy to decide whether to bid or pass.
- Agents return a Pydantic `BidDecision` object that includes:
  - Whether they will bid.
  - The proposed bid amount (if any).
  - The score they assigned to the property.

Strategies such as “aggressive”, “conservative” and “analytical” differ in how close they bid to their internal valuation and how quickly they increase their bids across rounds.

### Auction orchestrator (S2, S3)

#### `auction.py`

The orchestrator coordinates auctions across multiple buyer agents.

- **Configuration**
  - Reads `auction_config.json` to construct agents and set `max_properties`.
  - Falls back to built‑in example agents if the config file is missing.
- **Property selection**
  - Uses `load_property_docs` and `parse_header_and_body` to select a subset of properties for auction.
  - Works directly with the same metadata fields as the RAG pipeline.
- **Auction loop**
  - For each property:
    - Runs bidding rounds.
    - Calls `decide_bid` for every agent in each round.
    - Accepts only bids that:
      - Are strictly higher than the current price.
      - Stay within the agent’s budget and internal valuation.
    - Stops when an entire round passes with no valid bids.
    - Determines the winner as the agent with the final highest bid.
- **Output and logging**
  - Prints a readable summary to the console:
    - Basic property information.
    - All bids per round, including each agent’s score.
    - Winner and final price.
  - Serializes results to JSON under `data/auction_logs/`:
    - One file per run.
    - Each entry includes the property id, final outcome and the complete bid history.

This covers the “Should” requirements: configurable agents, an orchestrator, structured outputs and a clear audit trail of how the auction unfolded.

### Possible extensions

The current design leaves room for a few straightforward improvements:

- Add a small supervised model (price prediction or classification) that uses the parsed metadata and some text features.
- Let agents call the LLM to reason about specific properties before bidding.
- Replace the manual auction loop with a dedicated orchestration framework if needed for larger simulations.

For the purposes of the assessment, the existing implementation focuses on clarity and simplicity while touching all required parts of the system.

