from typing import Optional,List
import pprint
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
load_dotenv()
model = init_chat_model("gpt-5.4-nano")


class Movie(BaseModel):
    title: str 
    release_year : Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)
prompt = ChatPromptTemplate.from_messages([
    ('system',"""
Extract movie information from the paragraph and i want output in the below json
     {format_instructions}
"""),
("human","{paragraph}")
]
)

para = input("Give your paragraph : ")

final_prompt = prompt.format_messages(format_instructions = parser.get_format_instructions,paragraph = para)

response = model.invoke(final_prompt)
movie_data = parser.parse(response.content)

pprint.pprint(movie_data)

