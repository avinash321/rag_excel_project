# rag_excel_project
RAG Learning Project with Excel as External Data

pip install pandas sentence-transformers faiss-cpu huggingface_hub

1) Embedding Model: all-MiniLM-L6-v2
2) Vector DB: FAISS
3) LLM: TinyLLaMA  (or) Phi-3 Mini

=====================================================================

TinyLLaMA:
1 billion parameter  - Local LLM

1) Download:
ollama.com

Ollama (the engine):
Ollama = Docker for LLMs (but simpler)
Ollama is NOT an LLM.
Ollama is a TOOL / runtime to run LLMs locally.

Ollama = tool/runtime
TinyLLaMA, Phi-3 = LLMs

🔹 Ollama (the engine)
Downloads LLMs
Runs them on your CPU/GPU
Manages memory & quantization
Exposes a local API

Think:
LLM = engine block
Ollama = car that runs the engine

=================================================================
1) Install ollama tool
2) ollama run tinyllama
3) Local API: http://localhost:11434
Model management:
ollama list
ollama pull phi3
ollama rm tinyllama
=================================================================

Ollama software: (200 MB)
Each LLM you download adds space.
TinyLLaMA  : ~1–2 GB
Models are stored in:  C:\Users\avinash\.ollama\



