from rag.retriever import get_retriever

retriever = get_retriever()

docs = retriever.invoke(
    "What skills are needed to become a data scientist?"
)

for d in docs:
    print(d.page_content)
