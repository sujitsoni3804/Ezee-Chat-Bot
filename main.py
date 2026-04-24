import os
import json
import uuid
import time
import asyncio
import uvicorn
from dotenv import load_dotenv
load_dotenv()
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from pydantic import BaseModel

from scripts.database import engine, Base, get_db
from scripts.models import Session as DBSession, ChatLog
from scripts.extractor import extract_text_from_pdf, extract_text_from_url
from scripts.chunker import chunk_text
from scripts.vector_db import store_embeddings
from scripts.llm_engine import generate_rag_stream
from scripts.config import FALLBACK_MESSAGE, INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS, USD_TO_INR_RATE

# App Initialization & SQLite Table Creation
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Eze Chatbot API")

# Mount the static directory to serve frontend assets
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")

# POST /upload Endpoint
@app.post("/upload")
async def upload_document(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    custom_name: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    bot_id = str(uuid.uuid4())
    
    async def upload_stream():
        try:
            yield json.dumps({"step": "Initializing upload...", "progress": 10}) + "\n"
            
            extracted_text = ""
            doc_type = ""
            loop = asyncio.get_event_loop()
            
            if file and file.filename.lower().endswith(".pdf"):
                yield json.dumps({"step": "Reading PDF file...", "progress": 20}) + "\n"
                file_bytes = await file.read()
                
                yield json.dumps({"step": "Extracting text & initializing OCR (first run will download 100MB model)...", "progress": 40}) + "\n"
                extracted_text = await loop.run_in_executor(None, extract_text_from_pdf, file_bytes)
                doc_type = "PDF"
            elif url:
                yield json.dumps({"step": f"Scraping URL...", "progress": 30}) + "\n"
                extracted_text = await loop.run_in_executor(None, extract_text_from_url, url)
                doc_type = "URL"
            elif text:
                yield json.dumps({"step": "Processing raw text...", "progress": 40}) + "\n"
                extracted_text = text
                doc_type = "Text"
            else:
                yield json.dumps({"error": "Please provide a PDF file, a URL, or raw text."}) + "\n"
                return

            if not extracted_text or not extracted_text.strip():
                yield json.dumps({"error": "Could not extract any meaningful text."}) + "\n"
                return

            yield json.dumps({"step": "Chunking text into semantic segments...", "progress": 60}) + "\n"
            # Determine source name for metadata
            src_name = ""
            if file and file.filename:
                src_name = file.filename
            elif url:
                src_name = url
            chunks = await loop.run_in_executor(None, lambda: chunk_text(extracted_text, source_name=src_name, doc_type=doc_type))
            
            yield json.dumps({"step": f"Generating {len(chunks)} embeddings and saving to vector database...", "progress": 80}) + "\n"
            await loop.run_in_executor(None, store_embeddings, bot_id, chunks)

            if custom_name and custom_name.strip():
                final_name = custom_name.strip()
            else:
                short_id = bot_id[:4]
                if file and file.filename:
                    final_name = f"{file.filename} #{short_id}"
                elif url:
                    from urllib.parse import urlparse
                    domain = urlparse(url).netloc or url[:20]
                    final_name = f"{domain} #{short_id}"
                else:
                    import random
                    random_suffix = random.randint(1000, 9999)
                    final_name = f"Raw Text Snippet #{random_suffix}"

            new_session = DBSession(
                session_id=bot_id,
                name=final_name,
                document_type=doc_type
            )
            db.add(new_session)
            db.commit()

            yield json.dumps({"step": "Finalizing setup...", "progress": 100, "bot_id": bot_id, "name": final_name}) + "\n"
            
        except asyncio.CancelledError:
            print("Upload cancelled by user.")
            raise
        except Exception as e:
            print(f"Error processing upload: {e}")
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(upload_stream(), media_type="application/x-ndjson")


# POST /chat Endpoint
class ChatRequest(BaseModel):
    bot_id: str
    user_message: str
    conversation_history: Optional[List[Dict[str, Any]]] = []

@app.post("/chat")
async def chat_endpoint(request: ChatRequest, db: Session = Depends(get_db)):
    # Verify session context exists
    session_exists = db.query(DBSession).filter(DBSession.session_id == request.bot_id).first()
    if not session_exists:
        raise HTTPException(status_code=404, detail="Bot not found.")

    async def stream_and_log():
        start_time = time.time()
        full_response = ""
        is_fallback = False
        analysis_data = {}
        
        try:
            # Consume the async generator, passing in client history
            async for chunk in generate_rag_stream(request.bot_id, request.user_message, request.conversation_history, db):
                if isinstance(chunk, dict) and "usage_metadata" in chunk:
                    analysis_data = chunk["usage_metadata"]
                else:
                    full_response += chunk
                    yield chunk
        finally:
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            # Identify if the engine had to use the fallback string
            lower_resp = full_response.lower()
            fallback_phrases = [
                FALLBACK_MESSAGE.lower(),
                "don't know", "do not know", "cannot find", "cannot answer",
                "not provided in the context", "not mentioned in the context",
                "does not mention", "i'm sorry", "i am sorry"
            ]
            if any(phrase in lower_resp for phrase in fallback_phrases):
                is_fallback = True
            
            # Estimate token usage if metadata is missing
            if analysis_data:
                est_prompt = analysis_data.get("prompt_token_count", 0)
                est_cand = analysis_data.get("candidates_token_count", 0)
                est_tokens = est_prompt + est_cand
                
                cost_usd = round((est_prompt / 1_000_000) * INPUT_COST_PER_1M_TOKENS + (est_cand / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS, 6)
                analysis_data["cost_usd"] = cost_usd
                analysis_data["cost_inr"] = round(cost_usd * USD_TO_INR_RATE, 4)
                analysis_data["latency_ms"] = latency_ms
                yield f"\n\n__ANALYSIS__{json.dumps(analysis_data)}"
            else:
                input_chars = len(request.user_message) + sum([len(str(m)) for m in request.conversation_history])
                output_chars = len(full_response)
                est_tokens = (input_chars + output_chars) // 4
            
            # Persist analytics to SQLite
            log_entry = ChatLog(
                session_id=request.bot_id,
                user_message=request.user_message,
                bot_response=full_response,
                latency_ms=latency_ms,
                token_usage=est_tokens,
                prompt_token_count=analysis_data.get("prompt_token_count") if analysis_data else None,
                candidates_token_count=analysis_data.get("candidates_token_count") if analysis_data else None,
                is_fallback=is_fallback
            )
            db.add(log_entry)
            db.commit()

    return StreamingResponse(stream_and_log(), media_type="text/event-stream")

@app.get("/sessions")
async def list_sessions(db: Session = Depends(get_db)):
    sessions = db.query(DBSession).order_by(DBSession.created_at.desc()).all()
    return [{"id": s.session_id, "name": s.name, "type": s.document_type} for s in sessions]


@app.get("/history/{bot_id}")
async def get_history(bot_id: str, db: Session = Depends(get_db)):
    logs = db.query(ChatLog).filter(ChatLog.session_id == bot_id).order_by(ChatLog.created_at.asc()).all()
    history = []
    for log in logs:
        tot_tok = log.token_usage if log.token_usage else 0
        est_cand_tok = log.candidates_token_count if log.candidates_token_count is not None else (len(log.bot_response) // 4)
        est_prompt_tok = log.prompt_token_count if log.prompt_token_count is not None else max(0, tot_tok - est_cand_tok)
        
        history.append({
            "role": "user",
            "content": log.user_message
        })
        cost_usd = round((est_prompt_tok / 1_000_000) * INPUT_COST_PER_1M_TOKENS + (est_cand_tok / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS, 6)
        
        history.append({
            "role": "assistant",
            "content": log.bot_response,
            "analysisData": {
                "latency_ms": log.latency_ms if log.latency_ms else 0,
                "total_token_count": tot_tok,
                "prompt_token_count": est_prompt_tok,
                "candidates_token_count": est_cand_tok,
                "cost_usd": cost_usd,
                "cost_inr": round(cost_usd * USD_TO_INR_RATE, 4),
                "is_fallback": log.is_fallback
            }
        })
    return history


# GET /stats/{bot_id} Endpoint
@app.get("/stats/{bot_id}")
async def get_stats(bot_id: str, db: Session = Depends(get_db)):
    logs = db.query(ChatLog).filter(ChatLog.session_id == bot_id).all()
    
    total_messages = len(logs)
    if total_messages == 0:
        return {
            "total_messages_served": 0,
            "average_response_latency_ms": 0,
            "estimated_token_cost_usd": 0.0,
            "unanswered_questions": 0
        }

    total_latency = sum(log.latency_ms for log in logs if log.latency_ms is not None)
    avg_latency = int(total_latency / total_messages)
    
    # Count how many times the RAG engine failed to find relevant context
    unanswered_count = sum(1 for log in logs if log.is_fallback)
    # Estimate cost using Gemini Flash exact pricing
    cost_usd = 0.0
    for log in logs:
        tot = log.token_usage if log.token_usage else 0
        cand = log.candidates_token_count if log.candidates_token_count is not None else (len(log.bot_response) // 4 if log.bot_response else 0)
        prompt = log.prompt_token_count if log.prompt_token_count is not None else max(0, tot - cand)
        cost_usd += (prompt / 1_000_000) * INPUT_COST_PER_1M_TOKENS + (cand / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    
    cost_usd = round(cost_usd, 6)

    return {
        "total_messages_served": total_messages,
        "average_response_latency_ms": avg_latency,
        "estimated_token_cost_usd": cost_usd,
        "unanswered_questions": unanswered_count
    }

@app.get("/stats/{bot_id}/details")
async def get_stats_details(bot_id: str, db: Session = Depends(get_db)):
    logs = db.query(ChatLog).filter(ChatLog.session_id == bot_id).order_by(ChatLog.created_at.desc()).all()
    
    details = []
    for log in logs:
        tot = log.token_usage if log.token_usage else 0
        cand = log.candidates_token_count if log.candidates_token_count is not None else (len(log.bot_response) // 4 if log.bot_response else 0)
        prompt = log.prompt_token_count if log.prompt_token_count is not None else max(0, tot - cand)
        c_usd = round((prompt / 1_000_000) * INPUT_COST_PER_1M_TOKENS + (cand / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS, 6)
        
        details.append({
            "created_at": log.created_at.isoformat(),
            "user_message": log.user_message[:100] + "..." if len(log.user_message) > 100 else log.user_message,
            "latency_ms": log.latency_ms,
            "token_usage": log.token_usage,
            "cost_usd": c_usd,
            "is_fallback": log.is_fallback
        })
    return details

@app.delete("/chat/{bot_id}")
async def delete_chat(bot_id: str, db: Session = Depends(get_db)):
    try:
        from scripts.vector_db import chroma_client
        try:
            chroma_client.delete_collection(name=bot_id)
        except Exception as e:
            print(f"Could not delete ChromaDB collection (may not exist): {e}")

        db.query(ChatLog).filter(ChatLog.session_id == bot_id).delete()
        db.query(DBSession).filter(DBSession.session_id == bot_id).delete()
        db.commit()
        return {"status": "success"}
    except Exception as e:
        print(f"Error deleting chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
