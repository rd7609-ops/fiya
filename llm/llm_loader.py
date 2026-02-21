from transformers import pipeline

def load_llm():
    return pipeline(
        "text-generation",
        model="gpt2",
        max_new_tokens=200
    )
