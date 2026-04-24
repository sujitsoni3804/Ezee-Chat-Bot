import os
import json
import asyncio
import requests
import httpx
from google.genai import types
from sqlalchemy.orm import Session
from scripts.models import ChatLog
from scripts.vector_db import chroma_client
from scripts.config import (
    GEMINI_LLM_MODEL,
    GEMINI_EMBEDDING_MODEL,
    SYSTEM_PROMPT,
    FALLBACK_MESSAGE,
    GREETING_TRIGGERS,
    GREETING_RESPONSE,
    RETRIEVAL_TOP_K,
)

_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

def _embed_text(text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float] | None:
    """Direct REST call to Google AI Studio embedding endpoint."""
    url = f"{_GEMINI_BASE}/{GEMINI_EMBEDDING_MODEL}:embedContent"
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

async def _stream_llm(
    model: str,
    contents: list,
    system_instruction: str,
    api_key: str,
):
    url = f"{_GEMINI_BASE}/models/{model}:streamGenerateContent"

    # Serialize types.Content objects → plain dicts for the REST payload
    contents_list = []
    for c in contents:
        parts_list = []
        for p in c.parts:
            if hasattr(p, "text") and p.text is not None:
                parts_list.append({"text": p.text})
        contents_list.append({"role": c.role, "parts": parts_list})

    payload = {
        "contents": contents_list,
        "systemInstruction": {"parts": [{"text": system_instruction}]},
    }

    async with httpx.AsyncClient(timeout=120.0) as http:
        async with http.stream(
            "POST",
            url,
            json=payload,
            params={"key": api_key, "alt": "sse"},
            headers={"Content-Type": "application/json"},
        ) as response:
            response.raise_for_status()
            usage_meta = None
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    for candidate in data.get("candidates", []):
                        for part in candidate.get("content", {}).get("parts", []):
                            if "text" in part and part["text"]:
                                yield part["text"]
                    if "usageMetadata" in data:
                        usage_meta = data["usageMetadata"]
                except (json.JSONDecodeError, KeyError):
                    pass

            if usage_meta:
                yield {
                    "usage_metadata": {
                        "prompt_token_count": usage_meta.get("promptTokenCount", 0),
                        "candidates_token_count": usage_meta.get("candidatesTokenCount", 0),
                        "total_token_count": usage_meta.get("totalTokenCount", 0),
                    }
                }

def get_chat_history(session_id: str, db_session: Session) -> list:
    try:
        logs = (
            db_session.query(ChatLog)
            .filter(ChatLog.session_id == session_id)
            .order_by(ChatLog.created_at.desc())
            .limit(3)
            .all()
        )
        logs.reverse()

        history = []
        for log in logs:
            if log.user_message:
                history.append(types.Content(role="user", parts=[types.Part.from_text(text=log.user_message)]))
            if log.bot_response:
                history.append(types.Content(role="model", parts=[types.Part.from_text(text=log.bot_response)]))

        return history
    except Exception as e:
        print(f"Error retrieving chat history for session {session_id}: {e}")
        return []

async def generate_rag_stream(session_id: str, user_message: str, client_history: list, db_session: Session):
    clean_msg = user_message.strip().lower()

    # 1. Greeting bypass
    if clean_msg in GREETING_TRIGGERS:
        yield GREETING_RESPONSE
        return

    # 2. Retrieval
    context_text = ""
    try:
        collection = chroma_client.get_collection(name=session_id)

        query_vector = None
        retries = 3
        for attempt in range(retries):
            try:
                query_vector = _embed_text(user_message, task_type="RETRIEVAL_QUERY")
                break
            except Exception as e:
                if attempt == retries - 1:
                    print(f"Embedding failed after {retries} attempts: {e}")
                else:
                    await asyncio.sleep(2 ** attempt)

        if query_vector:
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=RETRIEVAL_TOP_K,
                include=["documents", "metadatas", "distances"],
            )

            if results and results.get("documents") and results["documents"][0]:
                raw_docs = results["documents"][0]
                raw_metas = results.get("metadatas", [[]])[0]
                raw_dists = results.get("distances", [[]])[0]

                combined = sorted(
                    zip(raw_docs, raw_metas, raw_dists),
                    key=lambda x: x[1].get("chunk_index", 0),
                )

                context_blocks = []
                for doc, meta, dist in combined:
                    source = meta.get("source", "")
                    label = f"[Source: {source}] " if source else ""
                    context_blocks.append(f"{label}{doc}")

                context_text = "\n\n---\n\n".join(context_blocks)

    except Exception as e:
        print(f"ChromaDB retrieval error (session missing or no data): {e}")

    # 3. Fallback
    if not context_text.strip():
        yield FALLBACK_MESSAGE
        return

    # 4. LLM Streaming via direct REST
    try:
        system_prompt = SYSTEM_PROMPT.format(context_text=context_text)

        if client_history:
            history = []
            for msg in client_history:
                role = "model" if msg.get("role") == "assistant" else "user"
                content = msg.get("content", "")
                history.append(types.Content(role=role, parts=[types.Part.from_text(text=content)]))
        else:
            history = get_chat_history(session_id, db_session)

        all_contents = history + [
            types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
        ]

        async for item in _stream_llm(
            model=GEMINI_LLM_MODEL,
            contents=all_contents,
            system_instruction=system_prompt,
            api_key=_GEMINI_API_KEY,
        ):
            yield item

    except Exception as e:
        print(f"LLM streaming generation error: {e}")
        yield "\n[Error communicating with the Gemini engine.]"
