from langchain.tools import tool

@tool  #decorator to create tool 
def get_greeting(name: str):
    """Generate a greeting message""" #description of the tool 

    return f"Hello {name}, Welcome to AI world"

result = get_greeting.invoke({"name": "Farjul"})
print(result)
print(get_greeting.name) 