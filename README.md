# 🛡️ SafeGuard — AI-Powered Anti-Fraud Detection System

> **Multi-Agent AI Platform** | Plan-Execute-Reflect | RAG Engine | Audio/Video Deepfake Detection

[![Java](https://img.shields.io/badge/Java-17-orange)](https://openjdk.org/projects/jdk/17/)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-4.0-brightgreen)](https://spring.io/projects/spring-boot)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent-purple)](https://langchain-ai.github.io/langgraph/)
[![Vue](https://img.shields.io/badge/Vue-3-42b883)](https://vuejs.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

SafeGuard is a full-stack AI anti-fraud detection platform. It combines **LLM-based multi-agent orchestration** with **self-built RAG retrieval** and **deep learning models** (Wav2Vec2 for audio, XceptionNet for video) to detect scams across text, voice, and video.

---

## ✨ Highlights for Recruiters

| Area | What I Built |
|------|-------------|
| **Agent Orchestration** | LangGraph StateGraph with Plan→Execute→Reflection→Finalize loop, conditional routing, native Function Calling |
| **RAG Pipeline** | Self-built 8-step retrieval: rule filtering → query rewriting → hybrid chunking → BGE-M3 embedding → cross-encoder rerank → multi-factor scoring → dedup → Top-5 |
| **Memory System** | Dual-layer STM/LTM with importance-based promotion, Qdrant semantic search, JSON backup |
| **Degradation** | 3-tier graceful fallback: Qdrant→in-memory, BGE→n-gram hash, reranker→skip |
| **Full-Stack** | Java Spring Boot + Python LangGraph + Vue 3 + WeChat Mini Program + Docker Compose |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend Layer                            │
│  ┌──────────────────┐  ┌──────────────────────┐             │
│  │  Vue 3 Admin      │  │  WeChat Mini Program  │            │
│  │  (Element Plus)   │  │  (TDesign)            │            │
│  └────────┬─────────┘  └──────────┬────────────┘            │
├───────────┼───────────────────────┼─────────────────────────┤
│           ▼                       ▼                          │
│  ┌──────────────────────────────────────────────────┐       │
│  │         Java Spring Boot Backend (8080)           │       │
│  │                                                   │       │
│  │  AgentController ──── Forward/Proxy ──────────┐   │       │
│  │  RAGController    RAGService (self-built)      │   │       │
│  │  MemoryController MemoryService (STM/LTM)      │   │       │
│  │  DetectionService (HTTP → Python AI)           │   │       │
│  │  MyBatis-Plus + MySQL + JWT                    │   │       │
│  └───────────────────────────────────────────────┘   │       │
├──────────────────────────────────────────────────────┼───────┤
│                                          ▼            │       │
│  ┌──────────────────────────────────────────────┐    │       │
│  │   Python LangGraph Agent Service (8000)       │    │       │
│  │                                                │    │       │
│  │   ┌────────┐  ┌──────────┐  ┌────────────┐    │    │       │
│  │   │Planning│→│ Executor  │→│ Reflection │    │    │       │
│  │   └────────┘  │  ⇄ Tools │  └─────┬──────┘    │    │       │
│  │               └──────────┘        │            │    │       │
│  │   ┌───────────────────────────────┘            │    │       │
│  │   │  ToolNode: search_knowledge /               │    │       │
│  │   │  analyze_text / detect_audio / detect_video │    │       │
│  │   └─────────────────────────────────────────────┘    │       │
│  └──────────────────────────────────────────────────────┘       │
├──────────────────────────────────────────────────────────────────┤
│                    AI Inference Layer                             │
│  ┌─────────────────┐  ┌──────────────────────┐                   │
│  │ Audio Detection  │  │  Video Detection      │                  │
│  │ Flask + Wav2Vec2 │  │  Flask + XceptionNet  │                  │
│  │ (Port 5000)      │  │  (Port 5002)          │                  │
│  └─────────────────┘  └──────────────────────┘                   │
│                                                                  │
│  ┌──────────────────────────────────────────────┐                │
│  │  External APIs                                │               │
│  │  DeepSeek LLM  |  SiliconFlow BGE  |  Qdrant  │               │
│  └──────────────────────────────────────────────┘                │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🔄 LangGraph Agent Flow

```
START → Planning → Executor ⇄ Tools → Reflection → Finalize → END
                        │                    │
                        │ (conditional edge) │ (conditional edge)
                        ▼                    ▼
                  has tool_calls?      verdict: PASS → finalize
                  → tools node         verdict: RETRY → executor (max 2 retries)
                  → reflection
```

See [`agent-v2-learning-guide.md`](docs/agent-v2-learning-guide.md) for full walkthrough.

---

## 🧠 RAG Pipeline (Self-Built)

```
Query → ① RuleFilter → ② QueryRewriter → ③ HybridChunker
     → ④ BGE-M3 Embedding → ⑤ Qdrant HNSW Search
     → ⑥ Keyword Scoring → ⑦ Cross-encoder Rerank
     → ⑧ Multi-Factor Fusion + Dedup → Top-5 Results
```

**Degradation**: Qdrant↓ → in-memory fallback | BGE↓ → character n-gram hash | Reranker↓ → skip

See [`rag-design-guide.md`](docs/rag-design-guide.md) for full walkthrough.

---

## 🚀 Quick Start

### Prerequisites

- JDK 17+ · Maven 3.9+ · MySQL 8.0+ · Python 3.11 · Node 18+

### 1. Backend (Java)

```bash
cd backend
mysql -u root -p -e "CREATE DATABASE safeguard CHARACTER SET utf8mb4"
mvn compile
mvn spring-boot:run
# → http://localhost:8080/api/health
```

### 2. AI Inference Services (Python)

```bash
cd ai-services
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
# Audio: :5000  |  Video: :5002
```

### 3. LangGraph Agent Service (Python) — NEW in v2.0

```bash
cd agent-service
pip install -r requirements.txt
cp .env.example .env  # set LLM_API_KEY
python main.py
# → http://localhost:8000/health
```

### 4. Admin Panel (Vue)

```bash
cd web-admin
npm install
npm run dev
# → http://localhost:5173
```

### 5. WeChat Mini Program

Open WeChat DevTools → import `wechat-app/frontend/`

---

## 📂 Project Structure

```
SafeGuard/
├── backend/                  # Spring Boot (Java 17)
│   └── src/main/java/com/sdu/safeguard/
│       ├── agent/            # Agent SPI + Orchestrator (legacy)
│       │   └── tool/         # Tool SPI + RAG/Audio/Video Tools
│       ├── reasoning/        # CoT + ReAct engines
│       ├── rag/              # RAG pipeline (8-step, self-built)
│       ├── memory/           # STM/LTM dual-layer memory
│       ├── controller/       # REST controllers
│       ├── service/          # Business logic + Detection
│       ├── config/           # Spring Boot config
│       └── dto/              # Data transfer objects
├── agent-service/            # LangGraph Agent Service (Python) ★ NEW
│   ├── config.py             # Environment config
│   ├── state.py              # AgentState definition
│   ├── prompts.py            # 5 LLM prompt templates
│   ├── tools.py              # 4 @tool definitions + Function Calling
│   ├── graph.py              # LangGraph StateGraph (5 nodes, 3 conditional edges)
│   └── main.py               # FastAPI + SSE streaming
├── ai-services/              # Python AI inference
│   ├── audio/                # Wav2Vec2 audio deepfake detection
│   └── video/                # XceptionNet video deepfake detection
├── web-admin/                # Vue 3 Admin Panel
├── wechat-app/               # WeChat Mini Program
├── docker-compose.yml
└── docs/                     # Architecture & learning guides
    ├── agent-v2-design-doc.md
    ├── agent-v2-learning-guide.md
    └── rag-design-guide.md
```

---

## 🔧 Tech Stack

| Category | Technology |
|----------|-----------|
| **Backend** | Java 17 · Spring Boot 4.0 · MyBatis-Plus · MySQL |
| **Agent** | LangGraph · LangChain · DeepSeek Function Calling |
| **RAG** | HybridChunker · BGE-M3 · Qdrant HNSW · BGE-Reranker-V2-M3 · SiliconFlow |
| **AI Models** | Wav2Vec2 (HuggingFace) · XceptionNet (PyTorch) |
| **Memory** | Caffeine (STM) · Qdrant + JSON (LTM) · Importance scoring |
| **Frontend** | Vue 3 · Element Plus · ECharts · WeChat Mini Program · TDesign |
| **Infra** | Docker Compose · Nginx · JWT · SSE Streaming |

---

## 📖 Documentation

- [Agent v2.0 Design Doc](docs/agent-v2-design-doc.md) — Architecture changes & resume tips
- [LangGraph Learning Guide](docs/agent-v2-learning-guide.md) — Node-by-node code walkthrough
- [RAG Design Guide](docs/rag-design-guide.md) — 8-step pipeline deep dive

---

## 📝 License

MIT License

---

*Built with ❤️ as a graduation project at Shandong University*
