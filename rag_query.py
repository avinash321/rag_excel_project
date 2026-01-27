from sentence_transformers import SentenceTransformer
import warnings

import faiss
import ollama

warnings.filterwarnings("ignore")
model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("vector.index")

with open("data.csv") as f:
    documents = f.readlines()

def retrieve(query, k=2):
    q_vec = model.encode([query])
    _, idx = index.search(q_vec, k)
    return "".join([documents[i] for i in idx[0]])

def ask_llm(context, question):
    prompt = f"""
Use ONLY the context below.

Context:
{context}

Question:
{question}
"""
    response = ollama.chat(
        model="llama3:8b",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response["message"]["content"]

#question = "Tell me the highest paid employee name?"
question = "Did we have Infosys Ltd company in this list?"
context = retrieve(question)

print(ask_llm(context, question))