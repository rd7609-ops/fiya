import json
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DATA_PATH = "data/raw/careers.json"
INDEX_PATH = "embeddings/faiss_index"

os.makedirs(INDEX_PATH, exist_ok=True)

with open(DATA_PATH, "r", encoding="utf-8") as f:
    careers = json.load(f)

docs = []
for c in careers:
    text = f"""
Role: {c['role']}
Description: {c['description']}
Skills Required: {', '.join(c['skills'])}
Tools: {', '.join(c['tools'])}
Courses: {', '.join(c['courses'])}
"""
    docs.append(Document(page_content=text))

print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating FAISS index...")
db = FAISS.from_documents(docs, embedding_model)

db.save_local(INDEX_PATH)
print("FAISS index created successfully!")
