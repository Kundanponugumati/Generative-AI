from dotenv import load_dotenv

load_dotenv()
from langchain_openai import ChatOpenAI


model = ChatOpenAI(model="gpt-5")
response = model.invoke("write a poem on AI")

print(response.content)