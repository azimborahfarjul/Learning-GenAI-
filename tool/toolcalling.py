from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool

from rich import print


# 1 creating a tool
@tool
def get_text_length(text: str)-> int:
    """Returns the number of character in a given text"""

    return len(text)


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# 2 tool binding 
llm_tool = llm.bind_tools([get_text_length])



# 3 tool calling 


result = llm.invoke("hello")
# print(result.text)
# print(result)

llm_tool = llm.bind_tools([get_text_length])

result1 = llm_tool.invoke("hello")
# print(result1.text)
# print(result1)

result2 = llm.invoke("Returns the number the character in the given text : 'hello how are you ?'")

result3 = llm_tool.invoke("Returns the number the character in the given text : 'hello how are you ?'")

print(result2)
print(result3)

if result3.tool_calls:
    tool_call = result3.tool_calls[0]

tool_name = tool_call["name"]
tool_args = tool_call["args"]

tool_result = get_text_length.invoke(tool_args)

final_response = llm_tool.invoke(f"The length of the text is {tool_result}")
print(final_response) 
