from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import ToolMessage,HumanMessage
from rich import print

llm = init_chat_model("gpt-5.4-nano")

# creating tools

@tool
def get_text_length(text:str) -> int:
    """
    return the length of text user provided.
    """
    return len(text)

# tool lookup 
tools = {
    "get_text_length":get_text_length
}

# tool binding

llm_with_tool = llm.bind_tools([get_text_length])

query = input("enter your query: ")

chat_history = []
chat_history.append(HumanMessage(content=query))
response = llm_with_tool.invoke(chat_history)
chat_history.append(response)
tool_call = response.tool_calls[0]
if tool_call:
    result = tools[tool_call['name']].invoke(tool_call['args'])
    chat_history.append(ToolMessage(content=str(result),tool_call_id=tool_call["id"]))
    final_result = llm_with_tool.invoke(chat_history)
    chat_history.append(final_result)
    print(final_result.content)

print("*****")
print(chat_history)

