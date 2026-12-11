from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(
        page_content="Python is used in AI and Machine Learning",
        metadata={"topic": "Python", "category": "Programming"}
    ),
    Document(
        page_content="Machine Learning enables computers to learn patterns from data.",
        metadata={"topic": "Machine Learning", "category": "AI"}
    ),
    Document(
        page_content="Deep Learning uses neural networks with multiple layers.",
        metadata={"topic": "Deep Learning", "category": "AI"}
    )
]

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

result = vectorstore.similarity_search("What is used in AI",k=2)

for i in result:
    print(i.page_content)

retriver = vectorstore.as_retriever()

docs = retriver.invoke("Explain AI")

for i in docs:
    print(i)