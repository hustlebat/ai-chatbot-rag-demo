from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager
from enum import Enum
import sys
import os

# Fix Windows console encoding for emoji support
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from openai import OpenAI
import uvicorn

# ═══════════════════════════════════════════════════════════════
#  MULTI-PROVIDER LLM CONFIGURATION
# ═══════════════════════════════════════════════════════════════
# Supported providers: openai, deepseek, anthropic
# Set via environment variable: LLM_PROVIDER=deepseek
#
# Pricing comparison (per 1M tokens):
#   OpenAI GPT-4o-mini:  $0.15 input / $0.60 output
#   DeepSeek-V3:         $0.14 input / $0.28 output  <- ~50% cheaper
#   DeepSeek-R1:         $0.55 input / $2.19 output (reasoning)
#   Anthropic Claude 3 Haiku: $0.25 input / $1.25 output
# ═══════════════════════════════════════════════════════════════

class LLMProvider(str, Enum):
    OPENAI = "openai"
    DEEPSEEK = "deepseek"
    ANTHROPIC = "anthropic"

# ── Configuration ─────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

# OpenAI config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# DeepSeek config
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Anthropic config
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Model selection per provider
MODEL_MAP = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",      # DeepSeek-V3
    "deepseek-reasoner": "deepseek-reasoner",  # DeepSeek-R1
    "anthropic": "claude-3-haiku-20240307",
}

EMBEDDING_MODEL = "text-embedding-3-small"

# ── Lazy Client Initialization ────────────────
clients = {}
_anthropic_client = None

def _init_openai_client(api_key: str, base_url: str, name: str) -> bool:
    """Initialize an OpenAI-compatible client. Returns True on success."""
    global clients
    try:
        clients[name] = OpenAI(api_key=api_key, base_url=base_url)
        print(f"[OK] {name.capitalize()} client initialized")
        return True
    except Exception as e:
        print(f"[!]  Failed to init {name} client: {e}")
        return False

def _init_anthropic_client(api_key: str) -> bool:
    """Initialize Anthropic client. Returns True on success."""
    global _anthropic_client, clients
    try:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
        clients["anthropic"] = _anthropic_client
        print("[OK] Anthropic client initialized")
        return True
    except ImportError:
        print("[!]  Anthropic SDK not installed. Run: pip install anthropic")
        return False
    except Exception as e:
        print(f"[!]  Failed to init Anthropic client: {e}")
        return False

def init_clients():
    """Initialize all available LLM clients lazily."""
    global clients, _anthropic_client
    
    # OpenAI
    if OPENAI_API_KEY and not OPENAI_API_KEY.startswith("sk-dummy") and "openai" not in clients:
        _init_openai_client(OPENAI_API_KEY, OPENAI_BASE_URL, "openai")
    
    # DeepSeek
    if DEEPSEEK_API_KEY and not DEEPSEEK_API_KEY.startswith("sk-dummy") and "deepseek" not in clients:
        _init_openai_client(DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, "deepseek")
    
    # Anthropic
    if ANTHROPIC_API_KEY and not ANTHROPIC_API_KEY.startswith("sk-dummy") and "anthropic" not in clients:
        _init_anthropic_client(ANTHROPIC_API_KEY)

# ── Determine Active Provider ─────────────────
def get_active_provider() -> Optional[str]:
    """Get the active LLM provider based on availability and preference."""
    init_clients()
    if LLM_PROVIDER in clients:
        return LLM_PROVIDER
    elif clients:
        provider = list(clients.keys())[0]
        print(f"[!]  LLM_PROVIDER={LLM_PROVIDER} not available. Falling back to {provider}")
        return provider
    return None

# Embeddings client (OpenAI preferred, DeepSeek has no embedding API yet)
def get_embedding_client():
    init_clients()
    return clients.get("openai")

# ── Embedding Fallback ────────────────────────
# If no OpenAI key, try local sentence-transformers
local_embedding_model = None

def get_local_embedding(text: str) -> List[float]:
    """Use free local embeddings when no OpenAI key available"""
    global local_embedding_model
    if local_embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("🔄 Loading local embedding model (first time)...")
            local_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("[OK] Local embedding model loaded")
        except ImportError:
            raise RuntimeError(
                "No OpenAI API key and sentence-transformers not installed.\n"
                "Install: pip install sentence-transformers\n"
                "Or set OPENAI_API_KEY for OpenAI embeddings."
            )
    res = local_embedding_model.encode(text)
    if hasattr(res, "tolist"):
        return res.tolist()
    return list(res)

# ── Vector Store ──────────────────────────────
class VectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.use_local_embeddings = get_embedding_client() is None
    
    def add_document(self, text: str, metadata: dict = None):
        if self.use_local_embeddings:
            embedding = get_local_embedding(text)
        else:
            embedding = self._get_openai_embedding(text)
        self.documents.append({"text": text, "metadata": metadata or {}})
        self.embeddings.append(embedding)
    
    def _get_openai_embedding(self, text: str) -> List[float]:
        ec = get_embedding_client()
        if not ec:
            raise RuntimeError("No embedding client available")
        response = ec.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
    
    def search(self, query: str, top_k: int = 3) -> List[dict]:
        if not self.documents:
            return []
        
        if self.use_local_embeddings:
            query_embedding = get_local_embedding(query)
        else:
            query_embedding = self._get_openai_embedding(query)
        
        embeddings_array = np.array(self.embeddings)
        query_array = np.array(query_embedding)
        
        # Cosine similarity
        similarities = np.dot(embeddings_array, query_array) / (
            np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_array) + 1e-10
        )
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            {
                "text": self.documents[idx]["text"],
                "metadata": self.documents[idx]["metadata"],
                "score": float(similarities[idx])
            }
            for idx in top_indices
        ]

# ── Knowledge Base ────────────────────────────
SAMPLE_KNOWLEDGE = [
    {"text": "Our company offers AI automation services including n8n workflow design, custom AI chatbot development, and DevSecOps pipeline implementation. Pricing starts at $2,500 per project.", "metadata": {"category": "services"}},
    {"text": "The AI chatbot service includes: custom training on your documents, integration with your website or Slack, 30 days of support, and full documentation. Typical delivery time is 5-7 business days.", "metadata": {"category": "chatbot"}},
    {"text": "n8n workflow automation covers: lead enrichment, CRM integration, email automation, Slack notifications, and AI-powered content generation. We support Make.com and Zapier migrations.", "metadata": {"category": "automation"}},
    {"text": "DevSecOps services include: CI/CD pipeline setup with security scanning (SAST/DAST), container security with Trivy, infrastructure as code with Terraform, and SOC 2 compliance preparation.", "metadata": {"category": "security"}},
    {"text": "We support multiple AI providers: OpenAI (GPT-4o), DeepSeek (V3/R1), and Anthropic (Claude). This lets you optimize for cost, quality, or data privacy.", "metadata": {"category": "ai-providers"}},
    {"text": "Contact us at hello@aiautomation.dev or book a free 20-minute automation audit. We typically respond within 24 hours.", "metadata": {"category": "contact"}},
]

vector_store = VectorStore()

# ── LLM Chat Functions ────────────────────────
async def chat_with_openai(messages: list, model: str, max_tokens: int = 500) -> str:
    """Generic OpenAI-compatible chat (works for OpenAI + DeepSeek)"""
    init_clients()
    client = clients[active_provider]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.7,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content

async def chat_with_anthropic(messages: list, model: str, max_tokens: int = 500) -> str:
    """Anthropic Claude chat"""
    init_clients()
    # Convert OpenAI format to Anthropic format
    system_msg = ""
    anthropic_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_msg += msg["content"] + "\n"
        else:
            anthropic_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
    
    response = _anthropic_client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_msg.strip(),
        messages=anthropic_messages
    )
    return response.content[0].text

async def generate_response(messages: list) -> str:
    """Route to the appropriate LLM provider"""
    global active_provider
    if active_provider is None:
        active_provider = get_active_provider()
    
    model = MODEL_MAP.get(active_provider, "gpt-4o-mini")
    
    if active_provider == "anthropic":
        return await chat_with_anthropic(messages, model)
    else:
        # OpenAI-compatible: works for both OpenAI and DeepSeek
        return await chat_with_openai(messages, model)

# ── Lifespan (startup/shutdown) ───────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global active_provider
    print(f"\n>> AI Chatbot starting...")
    
    active_provider = get_active_provider()
    print(f"   Active provider: {active_provider or 'NOT CONFIGURED'}")
    print(f"   Available providers: {list(clients.keys())}")
    
    if not active_provider:
        print("[!]  No LLM API keys configured. Chatbot will use fallback responses.")
        print("   Set one of:")
        print("     OPENAI_API_KEY=sk-...")
        print("     DEEPSEEK_API_KEY=sk-...")
        print("     ANTHROPIC_API_KEY=sk-...")
    else:
        # Load knowledge base
        try:
            for doc in SAMPLE_KNOWLEDGE:
                vector_store.add_document(doc["text"], doc["metadata"])
            embedding_type = "local (sentence-transformers)" if vector_store.use_local_embeddings else "OpenAI"
            print(f"[OK] Loaded {len(SAMPLE_KNOWLEDGE)} documents ({embedding_type} embeddings)")
        except Exception as e:
            print(f"[!]  Failed to load knowledge base: {e}")
    
    yield
    print("\n~~ Server shutting down")

# ── FastAPI App ───────────────────────────────
app = FastAPI(title="AI Chatbot with RAG", version="2.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Models ────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = "default"
    use_rag: bool = True

class ChatResponse(BaseModel):
    response: str
    sources: List[dict]
    conversation_id: str
    provider: str = ""

class DocumentRequest(BaseModel):
    text: str
    metadata: Optional[dict] = None

# ── State ─────────────────────────────────────
conversations = {}
active_provider = None

# ── Endpoints ─────────────────────────────────
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    global active_provider
    if active_provider is None:
        active_provider = get_active_provider()
    
    if not active_provider:
        return ChatResponse(
            response=(
                "Hi! I'm your AI assistant. I'm almost ready -- just need an API key.\n\n"
                "I support multiple providers:\n"
                "* OpenAI (GPT-4o-mini)\n"
                "* DeepSeek (V3 -- 10x cheaper!)\n"
                "* Anthropic (Claude 3)\n\n"
                "Set DEEPSEEK_API_KEY or OPENAI_API_KEY and restart."
            ),
            sources=[],
            conversation_id=request.conversation_id,
            provider="none"
        )
    
    try:
        history = conversations.get(request.conversation_id, [])
        messages = [{
            "role": "system",
            "content": "You are a helpful AI assistant for an AI automation agency. Be concise, professional, and helpful. If you don't know something, say so."
        }]
        messages.extend(history[-5:])
        
        # RAG: Search knowledge base
        sources = []
        if request.use_rag:
            sources = vector_store.search(request.message, top_k=3)
            # Use threshold > 0.1 for local MiniLM embeddings (dot product cosine sim)
            relevant_sources = [s for s in sources if s['score'] > 0.1]
            if relevant_sources:
                context = "\n\n".join([
                    f"[Source {i+1}] {s['text']}"
                    for i, s in enumerate(relevant_sources)
                ])
                messages.append({
                    "role": "system",
                    "content": f"You are equipped with a RAG system. Relevant knowledge base context:\n\n{context}\n\nUse this context to answer the user's question accurately."
                })
        
        messages.append({"role": "user", "content": request.message})
        
        # Generate response via active provider
        ai_response = await generate_response(messages)
        
        # Store conversation history
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": ai_response})
        conversations[request.conversation_id] = history
        
        return ChatResponse(
            response=ai_response,
            sources=[
                {"text": s["text"], "score": round(s["score"], 3), "metadata": s["metadata"]}
                for s in sources if s['score'] > 0.5
            ],
            conversation_id=request.conversation_id,
            provider=active_provider
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/documents")
async def add_document(request: DocumentRequest):
    try:
        vector_store.add_document(request.text, request.metadata)
        return {"status": "success", "documents_loaded": len(vector_store.documents)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health():
    provider = active_provider or get_active_provider() or "none"
    return {
        "status": "healthy",
        "provider": provider,
        "available_providers": list(clients.keys()),
        "documents_loaded": len(vector_store.documents),
        "embedding_type": "local" if vector_store.use_local_embeddings else "openai"
    }

@app.get("/api/providers")
async def providers():
    """List available LLM providers and pricing"""
    return {
        "active": active_provider or get_active_provider() or "none",
        "available": list(clients.keys()),
        "pricing": {
            "deepseek": {"input_per_1m": 0.14, "output_per_1m": 0.28, "note": "~50% cheaper than GPT-4o-mini"},
            "openai": {"input_per_1m": 0.15, "output_per_1m": 0.60, "note": "Industry standard"},
            "anthropic": {"input_per_1m": 0.25, "output_per_1m": 1.25, "note": "Best for long context"},
        }
    }

@app.get("/")
async def root():
    return FileResponse("static/index.html")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
