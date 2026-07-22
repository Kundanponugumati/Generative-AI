
# for creating rag database first i need to take the document
# create chunks of the document
# now create embeddings and store in vector database

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()
file_path = "./deeplearning.pdf"
loader = PyMuPDF4LLMLoader(file_path)

docs = loader.load()
# print(docs[0].metadata)


text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=256)

vector_store = Chroma(
    collection_name="chunks",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)

vector_store.add_documents(chunks)