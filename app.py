"""Coffee Brewing RAG Assistant - Streamlit App
Generated from Coffee_Brewing_RAG_Assistant.ipynb.
"""

# @app-part 1: imports and settings
import csv
import hashlib
import html
import os
import re
from pathlib import Path

import chromadb
import streamlit as st
import pandas as pd
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"              # ChromaDB saves its files here (persistent)
COLLECTION_NAME = "knowledge_base"
DOCS_DIR = "docs"                 # sample documents, ingested automatically at start-up
CHUNK_SIZE = 800                  # characters per chunk (assignment: 500-1000)
CHUNK_OVERLAP = 100               # characters shared by neighbouring chunks
TOP_K = 4                         # chunks retrieved for each question
MIN_SIMILARITY = 0.30             # below this, a chunk is "not similar enough"

# Free Gemini models, tried in this order until one answers.
# Set the GEMINI_MODEL environment variable to try your own choice first.
GEMINI_MODELS = [m for m in (os.getenv("GEMINI_MODEL"), "gemini-3.5-flash-lite",
                             "gemini-3.1-flash-lite", "gemini-3.8-flash") if m]

NOT_FOUND_MSG = "Sorry, I couldn't find the answer to that in the documents."
REFUSAL_MSG = ("Sorry, I can't help with that request. "
               "Please rephrase your question politely and keep it on topic.")


# @app-part 2: loaders - one per file type
def group_lines(lines, source, label):
    """Join short lines/paragraphs into blocks of about CHUNK_SIZE characters,
    remembering which line or paragraph numbers each block covers."""
    pieces, buf, start = [], [], None
    for i, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        if start is None:
            start = i
        buf.append(line)
        if sum(len(x) for x in buf) >= CHUNK_SIZE:
            pieces.append({"text": "\n".join(buf), "source": source,
                           "location": f"{label} {start}-{i}"})
            buf, start = [], None
    if buf:
        pieces.append({"text": "\n".join(buf), "source": source,
                       "location": f"{label} {start}-{len(lines)}"})
    return pieces


def load_pdf(path):
    name = Path(path).name
    pieces = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pieces.append({"text": text, "source": name, "location": f"page {page_no}"})
    return pieces


def load_docx(path):
    paragraphs = [p.text for p in Document(path).paragraphs]
    return group_lines(paragraphs, Path(path).name, "paragraphs")


def load_txt(path):  # used for .txt and .md
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    return group_lines(lines, Path(path).name, "lines")


def load_csv(path):
    name = Path(path).name
    pieces = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for row_no, row in enumerate(csv.DictReader(f), start=1):
            text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            if text:
                pieces.append({"text": text, "source": name, "location": f"row {row_no}"})
    return pieces


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt,
           ".md": load_txt, ".csv": load_csv}


# @app-part 3: chunking and embeddings
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())          # tidy whitespace
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                # don't cut a word in half
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks


embedder = SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    return embedder.encode(texts, normalize_embeddings=True).tolist()


print("Embedding size:", len(embed(["test"])[0]))
print("Chunk lengths for a 2,000-character text:", [len(c) for c in chunk_text("word " * 400)])


# @app-part 4: ChromaDB - persistent store without duplicates
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ingest_file(path):
    """Load, chunk, embed and store one file. Returns a one-line status message."""
    path = Path(path)
    name, ext = path.name, path.suffix.lower()
    if ext not in LOADERS:
        return f"Skipped {name}: unsupported type (use PDF, DOCX, TXT, MD or CSV)."

    h = file_hash(path)
    if collection.get(where={"file_hash": h}, limit=1)["ids"]:
        return f"Skipped {name}: already in the knowledge base."

    ids, docs, metas = [], [], []
    for piece in LOADERS[ext](path):
        for chunk in chunk_text(piece["text"]):
            ids.append(f"{h[:16]}-{len(ids)}")          # stable id from the file content
            docs.append(chunk)
            metas.append({"source": piece["source"], "location": piece["location"],
                          "file_type": ext, "file_hash": h})
    if not docs:
        return f"Skipped {name}: no text found (is it a scanned image?)."

    old_ids = collection.get(where={"source": name})["ids"]   # same name, new content
    if old_ids:
        collection.delete(ids=old_ids)
    collection.upsert(ids=ids, documents=docs, embeddings=embed(docs), metadatas=metas)
    if old_ids:
        return f"Updated {name}: replaced the old version with {len(docs)} chunks."
    return f"Added {name}: {len(docs)} chunks."


def ingest_folder(folder=DOCS_DIR):
    folder = Path(folder)
    if not folder.exists():
        return []
    return [ingest_file(f) for f in sorted(folder.iterdir()) if f.suffix.lower() in LOADERS]


def knowledge_base_table():
    rows = {}
    for m in collection.get(include=["metadatas"])["metadatas"]:
        r = rows.setdefault(m["source"], {"File": m["source"],
                                          "Type": m["file_type"].lstrip(".").upper(), "Chunks": 0})
        r["Chunks"] += 1
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["File"]),
                        columns=["File", "Type", "Chunks"])


for message in ingest_folder():
    print(message)


# @app-part 5: retrieval
def retrieve(question, k=TOP_K):
    total = collection.count()
    if total == 0:
        return []
    res = collection.query(query_embeddings=embed([question]), n_results=min(int(k), total),
                           include=["documents", "metadatas", "distances"])
    return [{"text": doc, "source": meta["source"], "location": meta["location"],
             "similarity": round(1 - dist, 3)}           # cosine distance -> similarity
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0],
                                       res["distances"][0])]


# @app-part 6: banned words
def load_banned_words(path="banned_words.txt"):
    if not Path(path).exists():
        return []
    words = Path(path).read_text(encoding="utf-8").splitlines()
    return [w.strip().lower() for w in words if w.strip() and not w.strip().startswith("#")]


BANNED_WORDS = load_banned_words()


def contains_banned(text):
    low = (text or "").lower()
    return any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in BANNED_WORDS)


print("Banned words loaded:", BANNED_WORDS)


# @app-part 7: system prompt and Gemini call
SYSTEM_PROMPT = """You are the Home Coffee Brewing assistant.
Follow these rules strictly:
1. Answer ONLY with information found in the CONTEXT. Never use outside knowledge.
2. After each fact, cite the source file and location in square brackets,
   exactly as written in the context, e.g. [coffee_beans.csv, row 3].
3. Keep the answer short: at most 4 sentences or 4 bullet points.
4. If the answer is not in the CONTEXT, reply exactly: "I don't know based on the documents."
"""

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            try:
                import streamlit as st
                if "GEMINI_API_KEY" in st.secrets:
                    key = st.secrets["GEMINI_API_KEY"].strip()
            except Exception:
                pass
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to Streamlit Secrets, "
                               "environment variables, or Colab Secrets.")
        from google import genai
        from google.genai import types
        _llm = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
    return _llm


def build_prompt(question, hits):
    context = "\n\n".join(f"[{h['source']}, {h['location']}]\n{h['text']}" for h in hits)
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}"


def ask_llm(question, hits):
    """Returns (answer, model_used). Skips models that are busy, rate-limited or retired."""
    from google.genai import types
    client = get_llm()
    last_error = None
    for model in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=build_prompt(question, hits),
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                                                   temperature=0.2),
            )
            text = (resp.text or "").strip()
            return text or "I don't know based on the documents.", model
        except Exception as e:      # 503 busy, 429 quota, 404 retired: try the next model
            last_error = e
    raise RuntimeError(f"No Gemini model could answer. Last error: {last_error}")


# @app-part 8: the answer pipeline
def answer(question, top_k=TOP_K, min_similarity=MIN_SIMILARITY):
    """Runs the whole RAG pipeline for one question.
    Returns a dict: reply, hits (retrieved chunks), status, kind, model."""
    if contains_banned(question):
        return {"reply": REFUSAL_MSG, "hits": [], "kind": "blocked", "model": None,
                "status": "Blocked: the question contains a banned word."}

    hits = retrieve(question, top_k)
    used = [h for h in hits if h["similarity"] >= min_similarity]
    if not used:
        return {"reply": NOT_FOUND_MSG, "hits": hits, "kind": "notfound", "model": None,
                "status": f"Not found: no chunk reached the {min_similarity:.2f} similarity "
                          "cut-off, so Gemini was not asked."}

    try:
        reply, model = ask_llm(question, used)
    except Exception as e:
        return {"reply": f"The language model could not answer right now. ({e})", "hits": hits,
                "kind": "error", "model": None, "status": "Error while calling Gemini."}

    if contains_banned(reply):
        return {"reply": REFUSAL_MSG, "hits": hits, "kind": "blocked", "model": model,
                "status": "Blocked: the answer contained a banned word."}

    return {"reply": reply, "hits": hits, "kind": "ok", "model": model,
            "status": f"Answered by {model} from {len(used)} of {len(hits)} retrieved chunks."}


# @app-part 9: Streamlit interface
EXAMPLE_QUESTIONS = [
    "What grind size should I use for a French press?",
    "How long do whole beans stay fresh?",
    "Which bean is best for pour-over, and what does it cost?",
    "Why does my coffee taste sour?",
    "Who won the 2022 World Cup?",
]

def render_chunks_streamlit(hits, min_similarity):
    if not hits:
        st.info("No chunks retrieved yet.")
        return
    st.write(f"**Retrieved {len(hits)} chunk(s):**")
    for i, h in enumerate(hits, 1):
        used = h["similarity"] >= min_similarity
        tag_color = "green" if used else "red"
        status_tag = f":{tag_color}[{'sent to Gemini' if used else 'below cut-off'}]"
        with st.container(border=True):
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.markdown(f"**#{i} · {h['source']}** ({h['location']}) — {status_tag}")
            with col_b:
                st.caption(f"Similarity: **{h['similarity']:.3f}**")
            st.progress(min(max(float(h["similarity"]), 0.0), 1.0))
            st.text_area("Chunk text", value=h["text"], height=100, disabled=True, key=f"chunk_txt_{i}_{h['source']}")

def build_streamlit_app():
    st.set_page_config(page_title="Coffee Brewing RAG Assistant", page_icon="☕", layout="wide")

    st.markdown("""
        <div style="background: linear-gradient(135deg, #26160f 0%, #553222 55%, #8c5430 100%);
                    color: #fbf6f1; border-radius: 14px; padding: 20px 24px; margin-bottom: 20px;">
            <h1 style="margin: 0; color: #fff;">☕ Home Coffee Brewing Assistant</h1>
            <p style="margin: 6px 0 0; color: #f3e7da;">
                Ask anything about brewing coffee at home. Answers are grounded <b>strictly in the uploaded documents</b> with citations.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # Initialize session state for chat and settings
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    # Sidebar: Knowledge Base & Settings
    with st.sidebar:
        st.header("📚 Knowledge Base")
        kb_df = knowledge_base_table()
        total_files = len(kb_df)
        total_chunks = int(kb_df["Chunks"].sum()) if total_files > 0 else 0
        
        c1, c2 = st.columns(2)
        c1.metric("Files", total_files)
        c2.metric("Chunks", total_chunks)

        uploaded_files = st.file_uploader(
            "Upload documents (PDF, DOCX, TXT, MD, CSV)",
            type=["pdf", "docx", "txt", "md", "csv"],
            accept_multiple_files=True
        )
        if st.button("Ingest uploaded files", type="primary", use_container_width=True):
            if uploaded_files:
                temp_dir = Path("uploaded_docs")
                temp_dir.mkdir(exist_ok=True)
                messages = []
                for uf in uploaded_files:
                    target = temp_dir / uf.name
                    target.write_bytes(uf.getbuffer())
                    msg = ingest_file(target)
                    messages.append(msg)
                st.success("Ingestion complete!")
                for m in messages:
                    st.write(f"- {m}")
                st.rerun()
            else:
                st.warning("Please upload file(s) first.")

        st.markdown("### Document index")
        st.dataframe(kb_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.header("⚙️ Retrieval Settings")
        top_k = st.slider("Top-k chunks to retrieve", min_value=1, max_value=8, value=TOP_K, step=1)
        min_sim = st.slider("Minimum similarity cut-off", min_value=0.0, max_value=0.9, value=MIN_SIMILARITY, step=0.05)

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_result = None
            st.rerun()

    # Main Area: Chat & Retrieved Chunks
    tab_chat, tab_chunks = st.tabs(["💬 Chat Assistant", "🔎 Retrieved Chunks & Inspection"])

    with tab_chat:
        st.markdown("##### Quick example questions:")
        example_cols = st.columns(len(EXAMPLE_QUESTIONS))
        clicked_question = None
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if example_cols[i].button(q, key=f"ex_{i}", use_container_width=True):
                clicked_question = q

        # Display conversation history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Input handling
        prompt = st.chat_input("Ask a question about home coffee brewing...")
        question_to_ask = clicked_question or prompt

        if question_to_ask:
            st.session_state.messages.append({"role": "user", "content": question_to_ask})
            with st.chat_message("user"):
                st.markdown(question_to_ask)

            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base and generating answer..."):
                    result = answer(question_to_ask, top_k=top_k, min_similarity=min_sim)
                    st.session_state.last_result = result
                    st.markdown(result["reply"])
                    st.session_state.messages.append({"role": "assistant", "content": result["reply"]})

    with tab_chunks:
        if st.session_state.last_result:
            res = st.session_state.last_result
            st.info(f"Status: **{res['status']}** | Model: `{res.get('model')}`")
            render_chunks_streamlit(res.get("hits", []), min_sim)
            if res.get("hits"):
                with st.expander("Show chunks as structured table"):
                    df = pd.DataFrame([{"Source": h["source"], "Location": h["location"],
                                        "Similarity": h["similarity"], "Text": h["text"]}
                                       for h in res["hits"]])
                    st.dataframe(df, use_container_width=True)
        else:
            st.caption("Ask a question in the chat tab to inspect retrieved chunks and similarity scores here.")


if __name__ == "__main__":
    build_streamlit_app()
