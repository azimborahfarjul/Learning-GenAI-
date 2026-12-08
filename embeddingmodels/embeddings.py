from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model = 'gemini-embedding-2',
    dimesions = 64
)

vector = embeddings.embed_query("You are going to learn GenAI")

print(vector)