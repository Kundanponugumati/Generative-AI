from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
load_dotenv()


@tool
def get_greetings(name:str) -> str:
    """
    this function generates greeting message to the user
    """
    return f"hello {name} welcome to ai world"



response = get_greetings.invoke({"name":"kundan"})

print(response)
print(get_greetings.name,get_greetings.description,get_greetings.args)