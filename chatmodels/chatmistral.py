from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model

model = init_chat_model("ministral-8b-latest", model_provider="mistralai")

response = model.invoke("What is cricket ?")
print(response.content)