from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
load_dotenv()

search_tool = TavilySearchResults(max_results = 5)
model = init_chat_model("gpt-5.4-nano")
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant

summarize the following news into clear bullet points

{news}
""")
parser = StrOutputParser()
chain = prompt | model | parser 
result = search_tool.run("latest news of indian cricket team")
print(result)
print("*******")
response = chain.invoke({"news":result})
print(response)