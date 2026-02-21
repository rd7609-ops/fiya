from rag.retriever import get_retriever
from llm.llm_loader import load_llm

retriever = get_retriever()
llm = load_llm()

MAX_CONTEXT_CHARS = 1500   # SAFE for GPT-2
MAX_RESUME_CHARS = 1000

def generate_answer(query):
    # Retrieve docs
    docs = retriever.invoke(query)

    # Build limited context
    context = "\n".join(d.page_content for d in docs)
    context = context[:MAX_CONTEXT_CHARS]

    # Limit query (resume may be attached)
    query = query[:MAX_RESUME_CHARS]

    prompt = f"""
You are a career guidance assistant.

Use the context below to answer the question clearly and concisely.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm(
        prompt,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7
    )

    return response[0]["generated_text"].split("Answer:")[-1].strip()
