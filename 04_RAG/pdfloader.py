from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path

file_path = Path(__file__).parent / "deeplearning.pdf"
data = PyPDFLoader(file_path)
docs = data.load()
print(len(docs))