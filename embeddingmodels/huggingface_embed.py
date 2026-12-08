from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-base-en-v1.5",
    # dimensions = 64
)

texts = [
    "Hello this is Farjul",
    "Student at NIT Durgapur",
    "And how are you ?"
]

vector = embedding.embed_documents(texts)
print(vector)