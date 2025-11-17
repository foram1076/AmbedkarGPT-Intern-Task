#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AmbedkarGPT – a minimal RAG (Retrieval‑Augmented Generation) demo
=================================================================

* Load the speech.txt file
* Split it into bite‑size chunks
* Embed the chunks with HuggingFace sentence‑transformers (all‑MiniLM‑L6‑v2)
* Store embeddings in a local Chroma vector store
* Retrieve relevant chunks for a user question
* Generate an answer using Ollama's Mistral‑7B model
"""

import os
import sys
import argparse
from pathlib import Path

from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --------------------------------------------------------------------------- #
# Configuration constants – tweak them if you want a different behaviour
# --------------------------------------------------------------------------- #
CHROMA_PERSIST_DIR = "chroma_db"          # folder where the vectorstore lives
EMBED_MODEL_NAME   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE         = 300                 # characters per chunk
CHUNK_OVERLAP      = 30                  # overlap to keep context continuity
LLM_MODEL_NAME     = "mistral"           # Ollama model identifier
MAX_NEW_TOKENS     = 512                 # limit for generated answer length
TEMPERATURE        = 0.2                 # keep answers deterministic

# --------------------------------------------------------------------------- #
def build_vectorstore(speech_path: Path) -> Chroma:
    """
    1️⃣ Load the raw text
    2️⃣ Split into overlapping chunks
    3️⃣ Embed each chunk
    4️⃣ Persist the Chroma DB locally
    """
    if not speech_path.is_file():
        raise FileNotFoundError(f"Could not find speech file at {speech_path}")

    # 1️⃣ Load document
    loader = TextLoader(str(speech_path))
    docs = loader.load()

    # 2️⃣ Split
    splitter = CharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separator="\n",
    )
    chunks = splitter.split_documents(docs)

    # 3️⃣ Embeddings
    embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)

    # 4️⃣ Vectorstore (creates/opens persistent DB)
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    vectordb.persist()
    return vectordb


# --------------------------------------------------------------------------- #
def get_qa_chain(vectordb: Chroma) -> RetrievalQA:
    """
    Build a RetrievalQA chain that:
        – retrieves the top‑k relevant chunks
        – passes them + the user question to the LLM
        – returns the model's answer
    """
    # Retriever – you can tune `search_kwargs` (e.g. `k`) if you like
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    # LLM – Ollama wrapper; make sure `ollama serve` is running
    llm = Ollama(
        model=LLM_MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=MAX_NEW_TOKENS,
    )

    # Prompt template – makes the context explicit for the LLM
    PROMPT = """You are an AI assistant that answers questions **only** using the
provided context. If the answer cannot be found in the context, respond with
"Sorry, I don't know based on the given speech.".

Context:
{context}

Question: {question}
Answer:"""

    prompt = PromptTemplate(
        template=PROMPT,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt},
    )
    return qa_chain


# --------------------------------------------------------------------------- #
def interactive_loop(qa_chain: RetrievalQA) -> None:
    """
    Simple REPL – type a question, get an answer, repeat.
    Type 'exit', 'quit' or an empty line to stop.
    """
    print("\n=== AmbedkarGPT (RAG on Ambedkar's speech) ===")
    print("Ask any question about the speech. Type 'quit' or press Enter to exit.\n")

    while True:
        try:
            query = input("🗣️  Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if query.lower() in {"", "quit", "exit"}:
            print("\nGoodbye!")
            break

        answer = qa_chain.run(query)
        print("\n💬 Answer:\n", answer, "\n")


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="AmbedkarGPT – a tiny RAG demo using LangChain, Chroma and Ollama."
    )
    parser.add_argument(
        "-s",
        "--speech",
        type=str,
        default="speech.txt",
        help="Path to the speech.txt file (default: speech.txt in cwd).",
    )
    args = parser.parse_args()

    speech_path = Path(args.speech).resolve()
    print(f"🔎 Loading speech from: {speech_path}")

    # 1️⃣ Build (or load) the vector store
    if not Path(CHROMA_PERSIST_DIR).exists():
        print("⚙️  Vector store not found – building from scratch...")
        vectordb = build_vectorstore(speech_path)
    else:
        # Load existing DB (much faster)
        print("🔄 Loading existing vector store from disk...")
        embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
        vectordb = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedder,
        )

    # 2️⃣ Build the RetrievalQA chain
    qa_chain = get_qa_chain(vectordb)

    # 3️⃣ Start interactive Q&A
    interactive_loop(qa_chain)


if __name__ == "__main__":
    main()
