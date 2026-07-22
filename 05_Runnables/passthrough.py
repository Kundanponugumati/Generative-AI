from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnablePassthrough,RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

parser = StrOutputParser()
model = init_chat_model("gpt-5.4-nano")
code_prompt = ChatPromptTemplate.from_messages(
    [
        ("system","you are a code generator"),
        ("human","{topic}")
    ]
)

explain_prompt = ChatPromptTemplate.from_messages(
    [
        ("system","you are a help assistant who explain code in simple terms"),
        ("human","explain the following code in simple words: \n{code}")
    ]
)

# seq = code_prompt | model | parser | explain_prompt | model | parser
# response = seq.invoke({"topic":"write a code of palindrome in python"})
# print(response)

seq = code_prompt | model | parser
seq2 = RunnableParallel(
    {
        "code":RunnablePassthrough(),
        "explain": explain_prompt | model | parser
    }
)
chain = seq | seq2
response = chain.invoke({"topic":"write a code of palindrome in python"})
print(response["code"])
print(response["explain"])