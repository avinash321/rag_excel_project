from sentence_transformers import SentenceTransformer
import faiss
import ollama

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
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response["message"]["content"]

#question = "Tell me the highest paid employee name?"
question = "Can you give me the count of how many Males and Females are exist in this employee data?"
context = retrieve(question)

print(ask_llm(context, question))