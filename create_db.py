import os 
import re  # ADDED: to read the "retry in 27.69s" hint from Gemini quota errors
import time  # ADDED: to pace embedding calls under the free-tier tokens/minute cap
import logging  # ADDED
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import hashlib
model="models/gemini-embedding-001"
# directory where we save everything
CHROMA_DIR="vector_db"
# where we will save all the transcripts
COLLECTION_NAME="meeting_transcript"

# ADDED: Gemini free tier allows 30,000 embedding tokens per minute. Stay under it
# with a safety margin; override with EMBED_TOKENS_PER_MINUTE in .env if you upgrade.
EMBED_TOKENS_PER_MINUTE = int(os.getenv("EMBED_TOKENS_PER_MINUTE", "24000"))
EMBED_MAX_RETRIES = 6        # ADDED: retries per batch when a 429 still happens
EMBED_MAX_BATCH_DOCS = 100   # ADDED: Gemini accepts at most 100 texts per batch request

# creating the vector store
# ADDED: same transcript gives the same name, different transcript a different one
def collection_for(transcript: str) -> str:
    return "meeting_" + hashlib.md5(transcript.encode()).hexdigest()[:16]

def embedding_model():
   return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


# ADDED: rough token estimate (~3 chars per token, conservative so we never overshoot)
def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


# ADDED: read how long Google asks us to wait ("retry in 27.69s" / retryDelay '27s')
def _retry_delay_seconds(error, default: float = 60.0) -> float:
    message = str(error)
    match = (re.search(r"retry in ([\d.]+)s", message)
             or re.search(r"retryDelay['\"]?:\s*['\"]?([\d.]+)s", message))
    return float(match.group(1)) if match else default


# ADDED
def _is_quota_error(error) -> bool:
    message = str(error)
    return "RESOURCE_EXHAUSTED" in message or "429" in message


# ADDED: embed documents in small batches so a long transcript never exceeds the
# tokens-per-minute quota in one go. Previously Chroma.from_documents sent every
# chunk at once, which is what produced "429 RESOURCE_EXHAUSTED" on large recordings.
def _add_documents_throttled(vector_store: Chroma, docs: list, ids: list) -> None:
    batches, current, current_ids, current_tokens = [], [], [], 0
    for doc, doc_id in zip(docs, ids):
        tokens = _estimate_tokens(doc.page_content)
        if current and (current_tokens + tokens > EMBED_TOKENS_PER_MINUTE
                        or len(current) >= EMBED_MAX_BATCH_DOCS):
            batches.append((current, current_ids, current_tokens))
            current, current_ids, current_tokens = [], [], 0
        current.append(doc)
        current_ids.append(doc_id)
        current_tokens += tokens
    if current:
        batches.append((current, current_ids, current_tokens))

    window_start, used = time.time(), 0
    for n, (batch_docs, batch_ids, batch_tokens) in enumerate(batches, 1):
        elapsed = time.time() - window_start
        if elapsed >= 60:
            window_start, used = time.time(), 0
        elif used and used + batch_tokens > EMBED_TOKENS_PER_MINUTE:
            wait = 61 - elapsed
            print(f"Embedding quota pacing: waiting {wait:.0f}s before batch {n}/{len(batches)}")
            time.sleep(wait)
            window_start, used = time.time(), 0

        for attempt in range(EMBED_MAX_RETRIES):
            try:
                # ids make this an upsert, so a retried batch never duplicates chunks
                vector_store.add_documents(batch_docs, ids=batch_ids)
                break
            except Exception as e:
                if not _is_quota_error(e) or attempt == EMBED_MAX_RETRIES - 1:
                    raise
                wait = _retry_delay_seconds(e) + 2
                logging.warning("Embedding quota hit (batch %d/%d), retrying in %.0fs",
                                n, len(batches), wait)
                time.sleep(wait)
                window_start, used = time.time(), 0
        used += batch_tokens
        print(f"Embedded batch {n}/{len(batches)}")


def build_vector_store(transcript:str)->Chroma:
    print("Building Vector Store")
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200
    )
    chunks=splitter.split_text(transcript)
    docs=[
       Document(page_content=chunk,metadata={'chunkindex':i}) for i ,chunk in enumerate( chunks)
    ]
    embeddings=embedding_model()
    # CHANGED: previously everything was embedded in one call, which blew the free-tier quota:
    # vector_store=Chroma.from_documents(
    #     documents=docs,
    #     embedding=embeddings,
    #     collection_name=collection_for(transcript),
    #     persist_directory=CHROMA_DIR,
    # )
    collection = collection_for(transcript)
    vector_store=Chroma(
        collection_name=collection,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    # ADDED: stable ids per chunk -> chunks embedded on an earlier (or failed) run are
    # skipped, so re-processing the same recording costs no embedding quota.
    ids = [f"{collection}_{i}" for i in range(len(docs))]
    try:
        existing = set(vector_store.get(ids=ids, include=[])["ids"]) if ids else set()
    except Exception:
        existing = set()
    todo = [(doc, doc_id) for doc, doc_id in zip(docs, ids) if doc_id not in existing]
    if todo:
        _add_documents_throttled(vector_store, [d for d, _ in todo], [i for _, i in todo])
    else:
        print("Vector store already built for this transcript, reusing it")
    return vector_store

# CHANGED: optional transcript so it opens the same collection build_vector_store wrote
def load_vector_store(transcript: str = None)->Chroma:
    embeddings=embedding_model()
    vector_store=Chroma(
        collection_name=collection_for(transcript) if transcript else COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    return vector_store

#top k elements as retrived
def get_retriever(vector_store:Chroma,k: int =4):
    return vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={"k":k,"fetch_k":15,"lambda_mult":0.25},
    )
