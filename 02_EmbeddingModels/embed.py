from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions= 64
)

"""
here we have 2 methods 
embeddings.embed_documents()  -> for embedding list of texts
embeddings.embed_query() -> for embedding single text

"""
vector = embeddings.embed_query("netflix",)
print(vector)