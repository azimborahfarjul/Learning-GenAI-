from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model

model = init_chat_model("gemini-4-hydrogen", model_provider="google_genai")

response = model.invoke("What is cricket ?")
print(response.content[0].text)