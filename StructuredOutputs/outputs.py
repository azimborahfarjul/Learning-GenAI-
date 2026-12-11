
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser
load_dotenv()

class Movie(BaseModel):
    title: str
    release_year : Optional[int]
    genre: List[str]
    director: Optional[str]
    cast : List[str]
    rating : Optional[float]
    summary : str

parser = PydanticOutputParser(pydantic_object=Movie)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
Extract movie information from the paragraph

{format_instructions}

"""),
("human", "{paragraph}")
])

para = input("Give your paragraph")

final_Prompt = prompt.invoke(
    {'paragraph': para,
     'format_instructions': parser.get_format_instructions()
    }
)

response = model.invoke(final_Prompt)
data = parser.parse(response.text)
print(data)