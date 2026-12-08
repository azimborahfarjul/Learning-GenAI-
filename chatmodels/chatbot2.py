from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai")


messages = [
    SystemMessage(content="You are a funny ai agent")
]

print('------------------- Type 0 to exit ---------------------')
while True:
    prompt = input("You : ")
    messages.append(HumanMessage(content=prompt))
    if prompt == "0":
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.text))
    print("Bot : ",response.text)
    print('\n')