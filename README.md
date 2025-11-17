# AmbedkarGPT – AI Intern Assignment (RAG prototype)

A **tiny command‑line Q&A system** that answers questions **only** from a short speech
by Dr. B.R. Ambedkar.  
It showcases a full Retrieval‑Augmented Generation (RAG) pipeline built with:

| Component | Tech |
|-----------|------|
| Document loading & splitting | `langchain.document_loaders.TextLoader` & `CharacterTextSplitter` |
| Embeddings | HuggingFace **sentence‑transformers/all‑MiniLM‑L6‑v2** (no API keys) |
| Vector store | **ChromaDB** (local, persisted on disk) |
| LLM | **Ollama** → **Mistral‑7B** (free, runs locally) |
| Orchestration | **LangChain** (`RetrievalQA` chain) |

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Setup (step‑by‑step)](#setup-step-by-step)
- [Running the app](#running-the-app)
- [How it works (high‑level overview)](#how-it-works-high-level-overview)
- [Troubleshooting](#troubleshooting)
- [License & Credits](#license--credits)

---

## Prerequisites

| Tool | Version (tested) |
|------|-------------------|
| Python | 3.9 – 3.12 |
| Git | any recent version |
| **Ollama** (the local LLM server) | `v0.1.38` (or newer) |
| **Mistral‑7B** model (pulled via Ollama) | – |

> **Why Ollama?**  
> It runs the model **completely offline**, requires **no API keys** and provides a simple HTTP/CLI interface that LangChain can talk to.

---

## Setup – step by step

### 1️⃣ Clone the repository (or create a fresh folder)

```bash
git clone https://github.com/your‑username/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
