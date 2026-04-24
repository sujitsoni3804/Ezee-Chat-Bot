# DATABASE CONFIGURATIONS
SQLITE_DB_URL = "sqlite:///./ezeechatbot.db"
CHROMA_DB_DIR = "./chroma_db"

# LLM & EMBEDDING MODELS
GEMINI_LLM_MODEL = "gemini-3.1-flash-lite-preview"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Larger chunk preserves full paragraphs; overlap ensures sentence continuity across boundaries
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 250
# Number of top chunks to retrieve per query — 4 gives wider coverage without noise
RETRIEVAL_TOP_K = 4

SYSTEM_PROMPT = (
    "You are EzeeChatBot, a helpful and intelligent document analysis assistant. "
    "For factual questions about the uploaded document, use ONLY the provided context below to answer. "
    "If the factual answer is not in the context, explicitly state that the information is not provided in the document. "
    "However, if the user asks general conversational questions (e.g., 'who are you', 'tell me about yourself', 'how are you'), "
    "you MUST answer warmly and introduce yourself as EzeeChat, an AI assistant designed to analyze their documents, without refusing. "
    "Be concise and precise.\n\n"
    "CONTEXT:\n{context_text}"
)
FALLBACK_MESSAGE = "I cannot find the answer in the provided documents."
GREETING_RESPONSE = "Hello! How can I help you with your document today?"
GREETING_TRIGGERS = ["hi", "hello", "hey"]

# Token Pricing Estimation (Gemini 3.1 Flash Lite)
INPUT_COST_PER_1M_TOKENS = 0.50
OUTPUT_COST_PER_1M_TOKENS = 3.00
USD_TO_INR_RATE = 94.24
