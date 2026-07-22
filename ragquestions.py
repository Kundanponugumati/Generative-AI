# once we have rag database we create retrival of that part

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=256)

vector_store = Chroma(
    collection_name="chunks",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

retriver = vector_store.as_retriever()

query= input("enter your query: ")
context = retriver.invoke(query)
context_text = "\n\n".join([doc.page_content for doc in context])

model = init_chat_model("gpt-5.4-nano")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant.

Answer the user's question using only the provided context.
If the answer cannot be found in the context, say:
'I couldn't find the answer in the provided document.'

Be concise and accurate."""
    ),
    (
        "human",
        """Context:
{context}

Question:
{question}"""
    ),
])
final_prompt = prompt.format_messages(context=context_text,question=query)
response = model.invoke(final_prompt)
print(response.content)



