from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship

from scripts.database import Base

class Session(Base):
    __tablename__ = "sessions"
    session_id = Column(String, primary_key=True, index=True)
    name = Column(String, index=True)
    document_type = Column(String)  # Expected: 'PDF', 'URL', or 'Text'
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # One-to-many relationship: A session can have multiple chat logs
    chat_logs = relationship("ChatLog", back_populates="session", cascade="all, delete-orphan")


class ChatLog(Base):
    __tablename__ = "chat_logs"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("sessions.session_id"))
    user_message = Column(Text)
    bot_response = Column(Text)
    latency_ms = Column(Integer)     # Time taken to generate response
    token_usage = Column(Integer)    # Estimated or exact token count used
    prompt_token_count = Column(Integer, nullable=True) # Exact prompt tokens
    candidates_token_count = Column(Integer, nullable=True) # Exact output tokens
    is_fallback = Column(Boolean, default=False) # True if RAG retrieved no relevant context
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Many-to-one relationship: Links back to the Session
    session = relationship("Session", back_populates="chat_logs")
