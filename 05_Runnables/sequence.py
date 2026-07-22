from dotenv import load_dotenv
load_dotenv()

# we need prompttemplate,model,structured output

from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser


prompt = ChatPromptTemplate.from_template("explain what is {topic} in 50 words")
model = init_chat_model("gpt-5.4-nano")
parser = StrOutputParser()

chain = prompt | model | parser
response = chain.invoke({"topic":"deep learning"})
print(response)
