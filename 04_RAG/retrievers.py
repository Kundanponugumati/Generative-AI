"""
A retriever takes user query and return the most relevant documents or chunks from a database
there are 2 types of retriever
1. by data source(wikipedia,Arxiv,..)
2. by retrieval strategy(similarity,MMR,MultiQuery,...)
"""

# from langchain_community.retrievers import ArxivRetriever

# retriver = ArxivRetriever(load_max_docs=2,load_all_available_meta=True)

# docs = retriver.invoke("Large Language models")

# for i,doc in enumerate(docs):
#     print(f"Result:{i+1}: ")
#     print("summary:",doc.page_content[:500])


from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()


embedding = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=256)
vectorstore = Chroma(persist_directory="./chroma_langchain_db",embedding_function=embedding)

retriver = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

model = init_chat_model("gpt-5.4-nano")

#creting prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system",""" you are a helpful AI Assistant 
     use only the provided context to answer the question
     if the answer is not present in the context,
     say: "I could not find the answer in the document."
     """),
    ("user","""
    context: {context}, Question : {question}
""")
])


print("RAG System Created")
print("press 0 to exit")

while True:
    query = input("enter query:")
    if query == 0:
        break
    docs = retriver.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs]) 
    final_prompt = prompt.format_messages(context = context, question = query)
    response = model.invoke(final_prompt).content
    print(response)

