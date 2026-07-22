from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
client = OpenAI()

response = client.responses.create(
    model="gpt-5.4-nano",
    input="when do we need to use langchain and when do we use normal llm call",
    max_output_tokens=1000
)

print(response.output_text)