Here’s the complete updated **README.md** with the new **Demo Walkthrough** section included — ready for you to copy:

```markdown
# Enterprise Document Q&A — Generative AI + Agentic RAG Capstone

An agentic Retrieval-Augmented Generation (RAG) application that lets users
upload enterprise documents (PDF, TXT, CSV, Excel) and ask natural-language
questions about them. A four-agent pipeline plans, retrieves, reasons, and
validates each answer before it's shown to the user.

---

## 1. Architecture

```
                       ┌─────────────────────────┐
                       │      Streamlit UI        │
                       │   (app.py)               │
                       │  - file uploader         │
                       │  - chat interface        │
                       │  - knowledge base status │
                       │  - clear KB option       │
                       └───────────┬──────────────┘
                                   │
                     ┌─────────────┴─────────────┐
                     │                             │
           Document ingestion               Question answering
                     │                             │
          ┌──────────▼──────────┐        ┌─────────▼─────────────┐
          │ ingestion.py         │        │  orchestrator.py        │
          │ - extract text        │        │  (AgentOrchestrator)     │
          │   (PDF/TXT/CSV/XLSX)  │        │                          │
          │ - clean + chunk       │        │  1. PlannerAgent         │
          │ - error handling      │        │  2. RetrieverAgent       │
          └──────────┬──────────┘        │  3. ReasoningAgent       │
                     │                    │  4. ValidatorAgent       │
          ┌──────────▼──────────┐        │  - agent trace output    │
          │ vector_store.py      │◄───────┤                          │
          │ (ChromaDB, persistent) │      └──────────────────────────┘
          │ - OpenAI embeddings   │
          │ - cosine similarity   │
          └───────────────────────┘

          guardrails.py — cross-cutting input validation, grounding
          checks, retries, and safety controls.
```

**New sidebar features:**
- **Processing status** with progress updates and chunk counts.  
- **Knowledge base status** showing indexed documents and chunk metrics.  
- **Clear KB button** to reset the store and rerun the app.

**Expanded chat features:**
- Each turn shows **agent trace**: planner queries, retriever chunks, raw reasoner output, and validator checks.  
- Errors are surfaced clearly in the UI instead of hidden stack traces.

---

## 2. Agent Roles

| Agent | File | Responsibility |
|---|---|---|
| **PlannerAgent** | `agents/planner.py` | Generates focused search queries or flags non-retrieval questions. |
| **RetrieverAgent** | `agents/retriever.py` | Executes queries against vector store, merges and ranks results. |
| **ReasoningAgent** | `agents/reasoner.py` | Synthesizes grounded answers from retrieved context, citing sources. |
| **ValidatorAgent** | `agents/validator.py` | Checks retrieval grounding and validates answer faithfulness. |

`orchestrator.py` (`AgentOrchestrator`) coordinates the four agents and
produces an **AgentTrace** with detailed intermediate outputs.

---

## 3. Setup

### Prerequisites
- Python 3.10+
- An OpenAI API key ([platform.openai.com](https://platform.openai.com))

### Steps

```bash
# 1. Clone / unzip the project, then enter the folder
cd capstone_genai_rag

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env
# then edit .env and set OPENAI_API_KEY=sk-...

# 5. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Upload documents from the
sidebar, click **Process & Index Documents**, then ask questions in the
chat box.

---

## 4. Deployment

**Option A — Streamlit Community Cloud (simplest):**
1. Push this repo to GitHub (the `.gitignore` already excludes secrets
   and local data).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at `app.py`.
3. In the app's **Secrets** settings, add:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
4. Deploy. Note: Chroma's persistent storage on Community Cloud is
   ephemeral across redeploys — for a permanent knowledge base, point
   `CHROMA_DIR` at a mounted volume or swap in a hosted vector DB.

**Option B — Docker (for a private/internal server):**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```
Build and run:
```bash
docker build -t capstone-rag .
docker run -p 8501:8501 --env-file .env capstone-rag
```

**Option C — Any VM/VPS:** install Python, clone the repo, set the `.env`
file, and run `streamlit run app.py --server.port 8501` behind a reverse
proxy (nginx/Caddy) with TLS.

---

## 5. Configuration reference

All tunables live in `config.py` / `.env.example`:

| Variable | Default | Purpose |
|---|---|---|
| `CHAT_MODEL` | `gpt-4o-mini` | LLM used for planning, reasoning, validation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for the vector store |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking granularity |
| `TOP_K` | `5` | Chunks retrieved per search query |
| `SIM_THRESHOLD` | `0.15` | Minimum similarity for the Validator to consider retrieval "grounded" |
| `MAX_FILE_SIZE_MB` | `25` | Upload size guardrail |
| `MAX_QUESTION_LENGTH` | `500` | Input length guardrail |
| `MAX_AGENT_RETRIES` | `2` | Retries for transient LLM/API failures |

---

## 6. Reliability & safety controls (Task 9)

- **File validation** — rejects invalid extensions or oversized files.  
- **Error handling** — ingestion errors (`IngestionError`) and unexpected exceptions are caught and reported in the sidebar.  
- **Input validation** — unsafe or malformed questions are blocked.  
- **Grounding checks** — similarity threshold ensures answers are supported.  
- **Faithfulness validation** — second LLM call checks hallucinations.  
- **Retries with backoff** — transient failures retried automatically.  
- **Top-level exception handling** — friendly error messages instead of stack traces.

---

## 7. Known limitations

- **Scanned/image-only PDFs** have no extractable text and are rejected.  
- **Single local vector store** — ChromaDB runs embedded/local, not scalable for multi-user concurrency.  
- **No user/session isolation** — all uploaded docs share one collection.  
- **Cost/rate limits** — each question triggers multiple LLM calls.  
- **English-centric prompts** — multilingual support not tuned.  
- **No conversational memory across turns for retrieval** — each query is independent.

---

## 8. Project structure

```
capstone_genai_rag/
├── app.py                # Streamlit UI (Tasks 1, 2) + KB status + clear KB
├── config.py              # Centralized settings
├── ingestion.py            # Document loading + chunking + error handling (Tasks 3, 4)
├── vector_store.py          # ChromaDB wrapper (Tasks 5, 6)
├── guardrails.py            # Input validation, grounding checks, retries (Task 9)
├── orchestrator.py           # Agent pipeline coordination (Task 8)
├── agents/
│   ├── planner.py            # PlannerAgent
│   ├── retriever.py           # RetrieverAgent
│   ├── reasoner.py             # ReasoningAgent — RAG generation (Task 7)
│   └── validator.py            # ValidatorAgent
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md               # This file
```

---

## 9. Demo Walkthrough

Here’s how to use the app step by step:

1. **Launch the app**  
   Run `streamlit run app.py` and open `http://localhost:8501`.

2. **Upload documents**  
   Use the sidebar uploader to add PDFs, TXTs, CSVs, or Excel files.  
   Click **Process & Index Documents** — the sidebar shows progress and chunk counts.

3. **Check knowledge base status**  
   The sidebar displays how many documents and chunks are currently indexed.  
   Use **Clear KB** to reset the store and

---

## 10. Challenges & Lessons Learned

During development we encountered several issues that shaped the final design:

- **API quota exhaustion** — At one point, OpenAI API calls failed with `credit_balance_exhausted` errors.  
  *Lesson:* Always monitor usage and set up alerts or fallbacks to prevent downtime when rate limits or quotas are hit.

- **Embedding conversion errors** — We saw `argument 'query_embeddings': 'float' object cannot be converted to 'Sequence'`.  
  *Lesson:* Strict type handling is critical when passing embeddings to the vector store. We added validation and retries to catch malformed inputs.

- **Planner query edge cases** — Queries like “summarise this cocument” (typo) initially broke the pipeline.  
  *Lesson:* Input validation and typo tolerance are essential. Guardrails now reject malformed queries before hitting the agents.

- **Empty retrieval results** — Some queries returned zero chunks, causing downstream failures.  
  *Lesson:* The ValidatorAgent now detects insufficient grounding and returns a hedged response instead of crashing or hallucinating.

- **Error surfacing in UI** — Early versions hid stack traces, leaving users confused.  
  *Lesson:* We added clear error reporting in the sidebar and chat trace so users see what went wrong and why.

- **Knowledge base management** — Without a reset option, old documents cluttered the store.  
  *Lesson:* We introduced a **Clear KB** button to reset the vector store and rerun the app cleanly.

These challenges helped us strengthen the system’s **robustness, transparency, and user experience**. The lessons learned guided improvements in error handling, guardrails, and UI feedback.
