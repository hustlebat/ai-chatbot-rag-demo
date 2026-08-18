from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager
import os
import numpy as np
from openai import OpenAI
import tiktoken
import uvicorn

# ── Vector Store ──────────────────────────────
class VectorStore:
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def add_document(self, text: str, metadata: dict = None):
        embedding = self._get_embedding(text)
        self.documents.append({"text": text, "metadata": metadata or {}})
        self.embeddings.append(embedding)
    
    def _get_embedding(self, text: str) -> List[float]:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding
    
    def search(self, query: str, top_k: int = 3) -> List[dict]:
        if not self.documents:
            return []
        query_embedding = self._get_embedding(query)
        embeddings_array = np.array(self.embeddings)
        query_array = np.array(query_embedding)
        similarities = np.dot(embeddings_array, query_array) / (
            np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_array)
        )
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            {"text": self.documents[idx]["text"], "metadata": self.documents[idx]["metadata"], "score": float(similarities[idx])}
            for idx in top_indices
        ]

# ── Knowledge Base ────────────────────────────
SAMPLE_KNOWLEDGE = [
    {"text": "Our company offers AI automation services including n8n workflow design, custom AI chatbot development, and DevSecOps pipeline implementation. Pricing starts at $2,500 per project.", "metadata": {"category": "services"}},
    {"text": "The AI chatbot service includes: custom training on your documents, integration with your website or Slack, 30 days of support, and full documentation. Typical delivery time is 5-7 business days.", "metadata": {"category": "chatbot"}},
    {"text": "n8n workflow automation covers: lead enrichment, CRM integration, email automation, Slack notifications, and AI-powered content generation. We support Make.com and Zapier migrations.", "metadata": {"category": "automation"}},
    {"text": "DevSecOps services include: CI/CD pipeline setup with security scanning (SAST/DAST), container security with Trivy, infrastructure as code with Terraform, and SOC 2 compliance preparation.", "metadata": {"category": "security"}},
    {"text": "Contact us at hello@aiautomation.dev or book a free 20-minute automation audit. We typically respond within 24 hours.", "metadata": {"category": "contact"}},
]

vector_store = VectorStore()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "your-api-key-here"))

# ── Lifespan (startup/shutdown) ───────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key in ("your-api-key-here", "sk-dummy-key-for-startup"):
        print("⚠️  OPENAI_API_KEY not set. Chatbot will use fallback responses.")
        print("   Set your API key and restart: $env:OPENAI_API_KEY='sk-...'")
    else:
        try:
            for doc in SAMPLE_KNOWLEDGE:
                vector_store.add_document(doc["text"], doc["metadata"])
            print(f"✅ Loaded {len(SAMPLE_KNOWLEDGE)} documents into vector store")
        except Exception as e:
            print(f"⚠️  Failed to load knowledge base: {e}")
    yield
    print("👋 Server shutting down")

# ── FastAPI App ───────────────────────────────
app = FastAPI(title="AI Chatbot with RAG", version="1.0.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# ── Models ────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = "default"
    use_rag: bool = True

class ChatResponse(BaseModel):
    response: str
    sources: List[dict]
    conversation_id: str

class DocumentRequest(BaseModel):
    text: str
    metadata: Optional[dict] = None

# ── State ─────────────────────────────────────
conversations = {}

# ── Endpoints ─────────────────────────────────
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key in ("your-api-key-here", "sk-dummy-key-for-startup"):
        return ChatResponse(
            response="👋 Hi! I'm your AI assistant. I'm almost ready — my developer just needs to add an OpenAI API key. Once that's done, I'll be able to answer questions about AI automation services, pricing, and more!",
            sources=[],
            conversation_id=request.conversation_id
        )
    
    try:
        history = conversations.get(request.conversation_id, [])
        messages = [{"role": "system", "content": "You are a helpful AI assistant for an AI automation agency. Be concise, professional, and helpful."}]
        messages.extend(history[-5:])
        
        sources = []
        if request.use_rag:
            sources = vector_store.search(request.message, top_k=3)
            if sources:
                context = "\n\n".join([f"[Source {i+1}] {s['text']}" for i, s in enumerate(sources) if s['score'] > 0.7])
                messages.append({"role": "system", "content": f"Use this context:\n\n{context}"})
        
        messages.append({"role": "user", "content": request.message})
        
        response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, temperature=0.7, max_tokens=500)
        ai_response = response.choices[0].message.content
        
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": ai_response})
        conversations[request.conversation_id] = history
        
        return ChatResponse(
            response=ai_response,
            sources=[{"text": s["text"], "score": s["score"], "metadata": s["metadata"]} for s in sources if s['score'] > 0.7],
            conversation_id=request.conversation_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/documents")
async def add_document(request: DocumentRequest):
    try:
        vector_store.add_document(request.text, request.metadata)
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health():
    return {"status": "healthy", "documents_loaded": len(vector_store.documents)}

@app.get("/")
async def root():
    return FileResponse("static/index.html")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
