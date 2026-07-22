from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

model = init_chat_model("gpt-5.4-nano")
# print(model.invoke("hi how are you?").content)

"""
where data can be
1. in text files
2. in pdfs stored in local
3. in web pdfs

"""

notes_path = Path(__file__).parent / "notes.txt"
loader = TextLoader(notes_path, encoding="utf-8")
docs = loader.load()
# print(docs[0])

prompt = ChatPromptTemplate.from_messages([
    ("system","you are an ai that summarises the text in 50 words"),
    ("user","{data}")
])
final_prompt = prompt.format_prompt(data = docs)

response = model.invoke(final_prompt)
print(response.content)