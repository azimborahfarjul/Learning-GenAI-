from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model

model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai")



# print('------------------- Type 0 to exit ---------------------')
# while True:
#     prompt = input("You : ")
#     if prompt == "0":
#         break
#     response = model.invoke(prompt)
#     print(response.text)
#     print('\n')

# Here is problem is model has no chat history... so we have to create it. So we did in the following ways 



messages = [
]

print('------------------- Type 0 to exit ---------------------')
while True:
    prompt = input("You : ")
    messages.append(prompt)
    if prompt == "0":
        break
    response = model.invoke(messages)
    messages.append(response.text)
    print("Bot : ",response.text)
    print('\n')