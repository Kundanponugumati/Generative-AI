from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()

path = Path(__file__).parent / "GRU.pdf"
data = PyMuPDF4LLMLoader(path)
docs = data.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(docs)

# prompt = ChatPromptTemplate.from_messages([
# ("system","you are an ai assistant and your task is to give response based on context given in a simply way"),
# ("user","{context}")
# ])
# print(texts[0].page_content)
# model = init_chat_model("gpt-5.4-nano",max_tokens=100)
# final_prompt = prompt.format_messages(context=texts[0].page_content)
# response = model.invoke(final_prompt).content
# print(response)

#now we have splitted the document in to chunks so 
# next step is to create embeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions= 256
)
vectors = embeddings.embed_documents(texts)

# now we need to store these embeddings


vector_store = Chroma(
    collection_name="texts",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

# now do the semantic search for user query
vector_store.similarity_search("what is Recurrent Neural Networks?",k=3)

retriver = vector_store.as_retriever().invoke("Explain ")