from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda
load_dotenv()

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple word in 1-2 lines"
)
long_prompt = ChatPromptTemplate.from_template(
    "Explain {topic2} in simple word"
)


model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
parser = StrOutputParser()


# formatted_Shortprompt = short_prompt.format_messages(topic="AI")
# response = model.invoke(formatted_Shortprompt)
# final_output = parser.parse(response.text)
# print(final_output)


# paralell runnables 
chain = RunnableParallel({
    "short" : RunnableLambda(lambda x : x['short']) | short_prompt | model | parser,
    "large" : RunnableLambda(lambda x : x['large']) | long_prompt | model | parser
})
result = chain.invoke({
    "short" : {"topic" : "AI"},
    "large" : {"topic2" : "Deep Learning"}
})
print(result['short']) 
print(result['large']) 
