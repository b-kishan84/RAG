# 📚 Academic Research Assistant — RAG Pipeline

A command-line application that automatically downloads real academic research papers from the internet, builds a local vector knowledge base, and uses Google Gemini to answer your questions **strictly based on the retrieved scientific literature**.

---

## 🏗️ Project Structure

```
FINAL VOLUME/
├── main.py                  # Entry point — CLI controller
├── .env                     # API keys (GOOGLE_API_KEY, CORE_API_KEY)
├── src/
│   ├── config.py            # All configuration constants
│   ├── data_ingestion.py    # Paper search + PDF download + chunking
│   ├── database.py          # Vector DB management (ChromaDB)
│   └── retrieval_generation.py  # RAG pipeline — retrieval + LLM answer
├── downloads/               # Downloaded PDF files stored here
└── chroma_db/               # Persistent local vector database
```

---

## ⚙️ Configuration (`src/config.py`)

All application constants are defined here and auto-loaded into every module.

| Variable | Value | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | From `.env` | For Gemini LLM (chat only) |
| `CORE_API_KEY` | From `.env` | For searching academic papers online |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `CHAT_MODEL` | `gemini-2.5-flash` | Google Gemini model for answering |
| `CHROMA_PATH` | `./chroma_db` | Where the vector DB is persisted |
| `DOWNLOADS_DIR` | `./downloads` | Where PDFs are saved |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlapping characters between chunks |
| `RELEVANCE_THRESHOLD` | `0.65` | Minimum similarity score to use a result |
| `CORE_API_BASE_URL` | `https://api.core.ac.uk/v3` | CORE academic API endpoint |

---

## 🚀 How to Run

```bash
# Activate the virtual environment
source .venv/bin/activate

# Search the web, ingest papers, and answer
python main.py search "best crop to grow in red soil for humid region"

# Answer from existing local database only (no new downloads)
python main.py query "what crops grow in acid soil?"

# Interactive chat session
python main.py interactive
```

---

## 🔄 Full Application Flow — `search` Command

> **Example command:**
> ```bash
> python main.py search "best crop to grow in red soil for humid region"
> ```

---

### STEP 1 — CLI Entry Point (`main.py` → `main()`)

**Function:** `main()`
**File:** `main.py`

The `argparse` library parses the command-line arguments.

**Input:**
```
sys.argv = ["main.py", "search", "best crop to grow in red soil for humid region"]
```

**Output (`args` object):**
```python
Namespace(command='search', query='best crop to grow in red soil for humid region')
```

The function then calls `DatabaseManager()` to initialize the database connection (Step 2), followed by `download_and_process_papers(args.query)` (Step 3).

---

### STEP 2 — Database Initialization (`src/database.py` → `DatabaseManager.__init__()`)

**Function:** `DatabaseManager.__init__(self)`
**File:** `src/database.py`

**Input:** None (reads constants from `src/config.py`)

**What it does:**
1. Loads the local HuggingFace embedding model `all-MiniLM-L6-v2` into memory.
2. Opens (or creates) the ChromaDB vector store at `./chroma_db/`.

**Internal calls:**
```python
# Loads a 90MB model locally — no API calls, no rate limits
self.embedding_function = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

self.db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=self.embedding_function
)
```

**Output:** A `DatabaseManager` instance with `.db` and `.embedding_function` ready to use.

---

### STEP 3 — Paper Search (`src/data_ingestion.py` → `download_and_process_papers()`)

**Function:** `download_and_process_papers(query: str) -> list`
**File:** `src/data_ingestion.py`

**Input:**
```python
query = "best crop to grow in red soil for humid region"  # str
```

#### Sub-step 3a — CORE API Search (`CoreAPIClient.search_papers()`)

**Function:** `CoreAPIClient.search_papers(query, limit=5)`

Makes a POST request to the CORE academic database API.

**HTTP Request:**
```
POST https://api.core.ac.uk/v3/search/works
Headers: { "Authorization": "Bearer <CORE_API_KEY>" }
Body:
{
    "q": "best crop to grow in red soil for humid region",
    "limit": 5,
    "scroll": false,
    "fields": ["title", "downloadUrl"]
}
```

**Output (filtered — only papers with a downloadUrl):**
```python
[
    {"title": "Management of Acid Soils",          "downloadUrl": "https://..."},
    {"title": "L'agriculture brésilienne...",       "downloadUrl": "http://arxiv.org/abs/..."},
    {"title": "Alfalfa",                            "downloadUrl": "https://..."},
    {"title": "Convergent adaptations...",          "downloadUrl": "https://..."},
    {"title": "Livestock and water...",             "downloadUrl": "https://..."}
]
```

#### Sub-step 3b — arXiv URL Fix

If any `downloadUrl` points to an arXiv **abstract page** (`arxiv.org/abs/`), it is converted to a **direct PDF link** (`arxiv.org/pdf/`) automatically:

```python
# Before:
"http://arxiv.org/abs/1711.10902"

# After:
"http://arxiv.org/pdf/1711.10902"
```

#### Sub-step 3c — PDF Download

For each paper, a GET request is made. The `Content-Type` header is checked — only actual `application/pdf` responses are saved.

```python
response = requests.get(url, stream=True, timeout=15,
                        headers={"User-Agent": "Mozilla/5.0 ..."})

# Content-Type check:
if response.status_code == 200 and "pdf" in content_type.lower():
    # Save to disk
    with open("downloads/paper_2_9341.pdf", "wb") as f:
        f.write(response.content)
```

**Saved file example:**
```
downloads/paper_2_9341.pdf   (219 pages, French agricultural research paper)
downloads/paper_3_5532.pdf   (Alfalfa crop study)
downloads/paper_5_1122.pdf   (Livestock and water)
```

#### Sub-step 3d — PDF Text Extraction (`PyPDFLoader`)

Each saved PDF is loaded and its text extracted page by page using LangChain's `PyPDFLoader`.

**Input:** `"downloads/paper_2_9341.pdf"`

**Output (list of LangChain `Document` objects, one per page):**
```python
[
    Document(
        page_content="...Les sols ferrallitiques rouges-jaunes... rotation de cultures...",
        metadata={"source": "downloads/paper_2_9341.pdf", "page": 0}
    ),
    Document(
        page_content="...Le système de semis direct permet de maintenir...",
        metadata={"source": "downloads/paper_2_9341.pdf", "page": 1}
    ),
    # ... more pages
]
```

#### Sub-step 3e — Text Chunking (`RecursiveCharacterTextSplitter`)

Each page document is split into smaller, overlapping chunks so the embedding model can handle them and context is not lost at boundaries.

**Config:**
```python
chunk_size    = 1000   # characters
chunk_overlap = 200    # characters overlap between consecutive chunks
```

**Input (1 Document, page 0):**
```
"Les sols ferrallitiques rouges-jaunes... (1500 chars)"
```

**Output (2 chunks from that 1 page):**
```python
[
    Document(
        page_content="Les sols ferrallitiques rouges-jaunes de la zone...(chunk 1, 1000 chars)",
        metadata={"source": "downloads/paper_2_9341.pdf", "page": 0}
    ),
    Document(
        page_content="...de la zone tropicale humide présentent une acidité...(chunk 2, ~700 chars)",
        metadata={"source": "downloads/paper_2_9341.pdf", "page": 0}
    )
]
```

**Final output of `download_and_process_papers()`:**
```python
# A flat list of all chunks from all successfully downloaded papers
all_chunks = [Document(...), Document(...), ...]  # e.g., 368 Document objects
```

---

### STEP 4 — Embedding & Storage (`src/database.py` → `DatabaseManager.add_documents()`)

**Function:** `DatabaseManager.add_documents(documents: list) -> bool`
**File:** `src/database.py`

**Input:**
```python
documents = [Document(...), Document(...), ...]  # 368 LangChain Document objects
```

**What it does:**
1. Passes all document text through the local `all-MiniLM-L6-v2` model to generate a **384-dimensional float vector** per chunk — entirely on your CPU, no API calls.
2. Stores the vector + original text + metadata into ChromaDB at `./chroma_db/`.

**Example — one chunk being embedded:**
```python
# TEXT INPUT to embedding model:
"Les sols ferrallitiques rouges-jaunes de la zone tropicale humide..."

# VECTOR OUTPUT (384 floats, normalized):
[0.023, -0.145, 0.381, 0.002, -0.219, ..., 0.087]  # 384 values
```

**ChromaDB stores 3 things per chunk:**
```
┌─────────────────────────────────────────────────┐
│ id:         "abc123-uuid"                        │
│ embedding:  [0.023, -0.145, 0.381, ...]          │
│ document:   "Les sols ferrallitiques rouges..."  │
│ metadata:   {"source": "paper_2_9341.pdf",       │
│              "page": 0}                          │
└─────────────────────────────────────────────────┘
```

**Output:** `True` (success)

---

### STEP 5 — RAG Pipeline Init (`src/retrieval_generation.py` → `RAGPipeline.__init__()`)

**Function:** `RAGPipeline.__init__(self, db_manager: DatabaseManager)`
**File:** `src/retrieval_generation.py`

**Input:** The `DatabaseManager` instance from Step 2.

**What it does:**
1. Creates a `ChatGoogleGenerativeAI` (Gemini 2.5 Flash) LLM client.
2. Builds a `ChatPromptTemplate` that instructs the LLM to answer **only from context**.
3. Builds the LangChain LCEL chain: `retriever → prompt → LLM`.

**The Prompt Template:**
```
You are a highly capable academic research assistant. Use the following pieces of retrieved 
context to answer the question. If the answer is not contained within the context, state 
clearly that you do not have enough information. Do not guess or use outside knowledge.

Context:
{context}

---
Question: {input}
Answer:
```

**Output:** A `RAGPipeline` instance with `self.retrieval_chain` ready to invoke.

---

### STEP 6 — Retrieval + Answer Generation (`src/retrieval_generation.py` → `RAGPipeline.generate_answer()`)

**Function:** `RAGPipeline.generate_answer(query: str) -> tuple[str, list]`
**File:** `src/retrieval_generation.py`

**Input:**
```python
query = "best crop to grow in red soil for humid region"  # str
```

#### Sub-step 6a — Vector Similarity Search (Retrieval)

`retrieval_chain.invoke()` internally calls `db.as_retriever(k=4)`.

The query string is embedded using the same local model:
```python
query_vector = embedding_model.embed_query("best crop to grow in red soil for humid region")
# → [0.051, -0.203, 0.419, ...]  (384 floats)
```

ChromaDB computes **cosine similarity** between this query vector and all 368 stored chunk vectors, returning the top 4 most relevant chunks:

```python
# Top 4 retrieved chunks (LangChain Document objects):
retrieved_docs = [
    Document(
        page_content="...Les sols ferrallitiques rouges-jaunes... la rotation soja-riz...",
        metadata={"source": "paper_2_9341.pdf", "page": 12}
    ),
    Document(
        page_content="...acid soils accounting for 63% of wet tropical regions...",
        metadata={"source": "paper_3_5532.pdf", "page": 3}
    ),
    Document(
        page_content="...soybean and rainfed rice achieve the highest productivity...",
        metadata={"source": "paper_2_9341.pdf", "page": 24}
    ),
    Document(
        page_content="...corrective fertilization with limestone improves yields...",
        metadata={"source": "paper_2_9341.pdf", "page": 18}
    )
]
```

#### Sub-step 6b — LLM Answer Generation

The 4 retrieved chunks are concatenated and injected into the prompt template as `{context}`. The filled prompt is sent to **Gemini 2.5 Flash** via the Google API.

**Prompt sent to Gemini (simplified):**
```
You are a highly capable academic research assistant...

Context:
[Chunk 1]: Les sols ferrallitiques rouges-jaunes... soja-riz...
[Chunk 2]: ...acid soils accounting for 63% of wet tropical regions...
[Chunk 3]: ...soybean and rainfed rice achieve the highest productivity...
[Chunk 4]: ...corrective fertilization with limestone improves yields...

---
Question: best crop to grow in red soil for humid region
Answer:
```

**Gemini API Response (`response` dict):**
```python
{
    "answer": "Based on the provided research context, **rainfed rice and soybean** are the best crops...",
    "context": [Document(...), Document(...), Document(...), Document(...)]
}
```

**Function output:**
```python
answer  = "Based on the provided research context, rainfed rice and soybean..."  # str
sources = [Document(...), Document(...), Document(...), Document(...)]            # list[Document]
```

---

### STEP 7 — Final Output (`main.py`)

**Function:** `main()` (final section)

The answer and sources are printed to the terminal:

```
=== ANSWER ===
Based on the provided research context, rainfed rice and soybean are the best crops
to grow in red (acid) soils in humid tropical regions...
==============
```

> **Note:** In `interactive` mode, sources are also printed:
> ```
> Sources Used:
> [1] downloads/paper_2_9341.pdf - Page: 12
> [2] downloads/paper_3_5532.pdf - Page: 3
> ```

---

## 📊 Full Data Flow Diagram

```
User CLI Input
      │
      ▼
main() [main.py]
      │
      ├──► DatabaseManager.__init__()          → Loads all-MiniLM-L6-v2 locally
      │         └── HuggingFaceEmbeddings()    → 384-dim embedding model (CPU)
      │         └── Chroma()                   → Opens ./chroma_db
      │
      ├──► download_and_process_papers(query)  [data_ingestion.py]
      │         └── CoreAPIClient.search_papers(query, limit=5)
      │                   └── POST /v3/search/works → [{title, downloadUrl}, ...]
      │         └── [arXiv URL fix: abs/ → pdf/]
      │         └── requests.get(url)           → PDF bytes
      │         └── PyPDFLoader(pdf_path)       → list[Document] (1 per page)
      │         └── RecursiveCharacterTextSplitter.split_documents()
      │                   └── list[Document] (chunks of 1000 chars, 200 overlap)
      │
      ├──► DatabaseManager.add_documents(chunks)
      │         └── HuggingFaceEmbeddings.embed_documents()
      │                   └── [0.023, -0.145, ...] × N chunks (384-dim each)
      │         └── Chroma.add_documents()      → Saves to ./chroma_db
      │
      └──► RAGPipeline(db_manager).generate_answer(query)
                └── Chroma.as_retriever(k=4)
                          └── embed query → cosine similarity → top 4 chunks
                └── ChatPromptTemplate.format(context=chunks, input=query)
                └── ChatGoogleGenerativeAI.invoke(prompt)  [Gemini 2.5 Flash]
                          └── (answer: str, context: list[Document])
      │
      ▼
Print Answer to Terminal
```

---

## 🧰 Tech Stack

| Component | Library | Purpose |
|---|---|---|
| CLI | `argparse` | Command-line interface |
| Paper Search | `requests` + CORE API | Find open-access academic PDFs |
| PDF Parsing | `langchain-community` PyPDFLoader | Extract text from PDFs |
| Text Splitting | `langchain-text-splitters` | Chunk text for embedding |
| Embeddings | `langchain-huggingface` + `sentence-transformers` | Local vector embeddings (free, no rate limits) |
| Vector DB | `langchain-chroma` + ChromaDB | Persist and query vectors locally |
| LLM | `langchain-google-genai` (Gemini 2.5 Flash) | Generate grounded answers |
| RAG Chain | `langchain` LCEL | Wire retrieval + LLM together |
| Config | `python-dotenv` | Load `.env` API keys |

---

## 🔑 Setup

1. Clone the project and create a virtual environment:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install langchain langchain-chroma langchain-google-genai langchain-community \
            langchain-huggingface sentence-transformers pypdf python-dotenv requests chromadb
```

2. Create your `.env` file:
```
CORE_API_KEY=your_core_api_key_here
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

Get your free CORE API key at: https://core.ac.uk/services/api/
Get your Gemini API key at: https://aistudio.google.com/

3. Run:
```bash
python main.py search "best crop to grow in red soil for humid region"
```
