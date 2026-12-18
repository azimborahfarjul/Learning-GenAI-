from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from rich import print

@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text"""
    return len(text)

tools = {
    "get_text_length": get_text_length
}

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tool = llm.bind_tools([get_text_length])

message = []
prompt = input("You: ")
message.append(HumanMessage(prompt))

result = llm_with_tool.invoke(message)
message.append(result)

# Only run the tool and re-invoke the LLM if a tool was actually requested
if result.tool_calls:
    for tool_call in result.tool_calls:
        tool_name = tool_call["name"]
        tool_message = tools[tool_name].invoke(tool_call)
        message.append(tool_message)

    result = llm_with_tool.invoke(message)

print(result.text)
