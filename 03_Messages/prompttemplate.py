from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain.messages import SystemMessage,HumanMessage,AIMessage
from langchain_core.prompts import ChatPromptTemplate



load_dotenv()
model = init_chat_model(model="gpt-5.4-nano")
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are a professional Movie Extraction Assistant.

Your task:
- Extract movie-related information from the given paragraph.

Rules:
- Return JSON only.

Output Format:
{{
  "title": "",
  "director": "",
  "actors": [],
  "genre": "",
  "release_year": ""
}}
"""
),

("user", 
 """ 
extract information from this paragraph
{paragraph}
""")
])

para = input("give your input: ")
final_prompt = prompt.format_messages(paragraph = para)
for msg in final_prompt:
    print(msg)
response = model.invoke(final_prompt)
print(response.content)
# print(model.invoke("captial city on chicago").content)
