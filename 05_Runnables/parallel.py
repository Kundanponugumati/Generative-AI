from dotenv import load_dotenv
load_dotenv()

# we need prompttemplate,model,structured output

from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda

short_prompt = ChatPromptTemplate.from_template("explain what is {short_topic1} and {short_topic2} in 50 words")
detail_prompt = ChatPromptTemplate.from_template("explain what is {detail_topic} in 150 words")
model = init_chat_model("gpt-5.4-nano")
parser = StrOutputParser()

runnable = RunnableParallel(
    {
        "short_chain" :RunnableLambda(lambda x : x["short_topic"]) | short_prompt | model | parser,
        "detail_chain" :RunnableLambda(lambda x : x["detail_topic"]) | detail_prompt | model | parser
    }
)
response = runnable.invoke(
    {"short_topic":
     {"short_topic1":"machine learning","short_topic2":"deep learning"},
     "detail_topic":"langchain"})
print(response["short_chain"])
print(response["detail_chain"])