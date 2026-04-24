import os
import time
import requests
import chromadb
from scripts.config import CHROMA_DB_DIR, GEMINI_EMBEDDING_MODEL

_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize a persistent ChromaDB client pointing to a local directory
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)


def _embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float] | None:
    url = f"https://generativelanguage.googleapis.com/v1beta/{GEMINI_EMBEDDING_MODEL}:embedContent"
    payload = {
        "model": GEMINI_EMBEDDING_MODEL,
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
    }
    response = requests.post(
        url,
        json=payload,
        params={"key": _GEMINI_API_KEY},
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json().get("embedding", {}).get("values")


def store_embeddings(session_id: str, chunks: list[dict]) -> None:
    if not chunks:
        print(f"No chunks provided to store for session: {session_id}")
        return

    try:
        collection = chroma_client.get_or_create_collection(
            name=session_id,
            metadata={"hnsw:space": "cosine"}
        )

        documents = []
        embeddings = []
        ids = []
        metadatas = []

        for chunk_obj in chunks:
            chunk_text = chunk_obj["text"]
            meta = chunk_obj.get("metadata", {})
            chunk_id = meta.get("chunk_id", f"chunk_{meta.get('chunk_index', 0)}")

            retries = 3
            embedding_vector = None
            for attempt in range(retries):
                try:
                    embedding_vector = _embed_text(chunk_text, task_type="RETRIEVAL_DOCUMENT")
                    break
                except Exception as e:
                    if attempt == retries - 1:
                        print(f"Failed to embed chunk {chunk_id} after {retries} attempts: {e}")
                    else:
                        time.sleep(2 ** attempt)

            if embedding_vector:
                safe_meta = {
                    k: (str(v) if not isinstance(v, (str, int, float, bool)) else v)
                    for k, v in meta.items()
                }
                documents.append(chunk_text)
                embeddings.append(embedding_vector)
                ids.append(chunk_id)
                metadatas.append(safe_meta)

        if documents:
            collection.upsert(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            print(f"Successfully embedded and stored {len(documents)} chunks for session {session_id}.")
        else:
            print(f"Failed to generate valid embeddings for session {session_id}.")

    except Exception as e:
        print(f"Error storing embeddings for session {session_id}: {e}")
        raise e
