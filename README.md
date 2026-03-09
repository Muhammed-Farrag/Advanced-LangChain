# ⚔️ Advanced LangChain Applications

**Lab Work 4** — A League of Legends-themed web application combining two AI-powered systems built with LangChain and Groq.

## 🛡️ Project 1: Enterprise Customer Support System

An intelligent customer support agent for **TechCorp** products:

- **Multi-product knowledge base** — FAISS vector stores over local `.txt` files
- **Conversation memory** — Multi-turn context via `ConversationBufferWindowMemory`
- **Specialised tools** — Order status lookup, human escalation, product spec queries
- **Structured responses** — Issue categorisation, confidence scoring, resolution steps
- **Products covered:** SmartHome Hub Pro, CloudSync Storage, SecureVPN Pro

## 🎓 Project 2: Academic Research Assistant

A multi-source research synthesiser that generates structured reports:

- **Multi-source search** — ArXiv papers, Wikipedia articles, DuckDuckGo web results
- **Relevance filtering** — Cosine-similarity scoring via sentence-transformers
- **Information synthesis** — Map-Reduce or Refine strategies via LCEL chains
- **Report generation** — Abstract, key findings, methodology, analysis, limitations
- **Citation management** — Full source tracking with formatted references

## 🚀 Quick Start

```bash
# 1. Clone / navigate to the project
cd "Lab Work 4-Advanced LangChain Applications"

# 2. Create a .env file with your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
python app.py
```

Open **http://localhost:7860** in your browser.

## ⚙️ Configuration

### Environment Variables (`.env`)

| Variable        | Description                       | Default                   |
|-----------------|-----------------------------------|---------------------------|
| `GROQ_API_KEY`  | Your Groq API key (required)      | —                         |
| `GROQ_MODEL`    | Model identifier                  | `llama-3.3-70b-versatile` |

## 📁 Project Structure

```
├── app.py                      # Flask launcher (unified UI)
├── customer_support_system.py  # Customer support backend
├── research_assistant.py       # Research assistant backend
├── requirements.txt            # Combined dependencies
├── .env                        # API keys (not committed)
├── knowledge_base/             # Support knowledge base (.txt files)
├── report_templates/           # Research report templates
├── templates/
│   └── index.html              # LoL Hextech-themed web interface
└── README.md
```

## 🎮 Tech Stack

| Component     | Technology                                      |
|---------------|-------------------------------------------------|
| **LLM**       | Groq (LLaMA 3.3 70B via `ChatGroq`)             |
| **Embeddings**| HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector DB** | FAISS                                            |
| **Web UI**    | Flask + custom HTML/CSS/JS (League of Legends theme) |
| **Research**  | ArXiv API, Wikipedia, DuckDuckGo                 |

---

*Powered by LangChain · Groq · FAISS · Flask*
