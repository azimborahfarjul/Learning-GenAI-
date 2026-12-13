from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple word"
)

model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")

parser = StrOutputParser()


# formatted_prompt = prompt.format_messages(topic="AI")
# response = model.invoke(formatted_prompt)
# final_output = parser.parse(response.text)
# print(final_output)


# runnables 
chain = prompt | model | parser

result = chain.invoke("AI")
print(result) 