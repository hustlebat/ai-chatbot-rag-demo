# 🤖 AI Chatbot with RAG (Retrieval-Augmented Generation)

A production-ready AI chatbot that answers questions based on your custom knowledge base using OpenAI embeddings and cosine similarity search.

## ✨ Features

- **RAG Architecture**: Retrieves relevant documents before generating responses
- **Real-time Chat**: WebSocket-ready FastAPI backend with beautiful UI
- **Vector Search**: Cosine similarity on OpenAI embeddings
- **Conversation Memory**: Maintains context across messages
- **Source Attribution**: Shows which documents were used for each answer
- **Docker Support**: One-command deployment

## 🚀 Quick Start

### Local Development

```bash
# 1. Clone and navigate
cd ai-chatbot-rag

# 2. Set your OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
python main.py

# 5. Open http://localhost:8000 in your browser
```

### Docker Deployment

```bash
# Set your API key
export OPENAI_API_KEY="sk-your-key-here"

# Run with Docker Compose
docker-compose up -d

# Open http://localhost:8000
```

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/chat` | POST | Send a message, get AI response with sources |
| `/api/documents` | POST | Add documents to the knowledge base |
| `/api/health` | GET | Health check + document count |

### Example API Call

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What services do you offer?",
    "use_rag": true
  }'
```

**Response:**
```json
{
  "response": "We offer AI automation services including n8n workflow design...",
  "sources": [
    {
      "text": "Our company offers AI automation services...",
      "score": 0.89,
      "metadata": {"category": "services"}
    }
  ],
  "conversation_id": "demo-123456"
}
```

## 🎥 Loom Demo Script

> **"Hi, I'm showing an AI chatbot I built for a client. Watch this:"**
> 
> 1. **Show the UI** — clean, modern interface
> 2. **Ask: "What services do you offer?"** → Bot answers from knowledge base, shows sources
> 3. **Ask: "How much does the chatbot service cost?"** → Bot pulls pricing from docs
> 4. **Show the code** — FastAPI backend, vector search, OpenAI integration
> 5. **Show Docker deployment** — one command to production
> 
> **"This is fully customizable — swap in any documents, deploy to any cloud."

## 🔧 Customization

Replace `SAMPLE_KNOWLEDGE` in `main.py` with your own documents, or use the `/api/documents` endpoint to add them dynamically.

## 💰 Value for Clients

- **Setup fee**: $2,500–$5,000
- **Monthly maintenance**: $300–$800
- **Typical ROI**: Replaces 1–2 FTEs in customer support
