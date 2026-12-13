from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough 
load_dotenv()

code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}")
])
explain_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant who explains code in simple language"),
    ("human", "Explain the code in simple word: \n{code}")
])


model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
parser = StrOutputParser()


sequence = code_prompt | model | parser | explain_prompt | model | parser 

result = sequence.invoke({"topic" : "Write a code of palindrom in python"})

print(result)  # here we will get the final output that is the explanation of the code bcz the code is lost after the first parser.... to get that code we will use runnable pass through 


seq = code_prompt | model | parser

seq2 = RunnableParallel({
    "code" : RunnablePassthrough(), 
    "explanation" : explain_prompt | model | parser
})

chain = seq | seq2

result = chain.invoke({"topic": "Write code for palindrom"})

print(result['code'])
print(result['explaination'])
