from dotenv import load_dotenv
load_dotenv()

import os # 
import requests # for hitting any apis in web
from rich import print
from langchain.chat_models import init_chat_model
model = init_chat_model("gpt-5.4-nano")

from langchain.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage
from langchain_tavily import TavilySearch
from langchain_core.prompts import ChatPromptTemplate

# tools creation

#weather tool

@tool
def get_weather(city:str) ->str :
    """
    get current weather of a city by calling openweather api
    """
    print("** inside weather tool **")
    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
    "q": city,
    "appid": os.getenv("OPENWEATHER_API_KEY"),
    "units": "metric"
    }

    response = requests.get(url, params=params)
    data = response.json()
    print(data)
    if response.status_code !=200:
        return f"Error: {data.get('message','could not fetch weather')}"
    
    temp = data['main']['temp']
    description = data['weather'][0]['description']
    return f"weather in city {city}: {description},{temp}°C"

# print(get_weather.invoke("doha"))

search_tool = TavilySearch(max_results=3)
@tool
def get_latest_news(city:str) -> str:
    """
    get latest news about the city
    """
    print("** inside news tool**")
    query = f"give me latest news about the {city}"
    results = search_tool.invoke(query)
    return str(results)

# print(get_latest_news.invoke("hyderabad"))

tools = {
    "get_latest_news":get_latest_news,
    "get_weather":get_weather
}

llm_with_tools = model.bind_tools([get_latest_news,get_weather])

# Agent Loop

messages= []

print("City Intelligence System")
print("type exit to quit")

while True:
    user_input = input("enter your query: ")
    if user_input.lower() == "exit":
        break

    messages.append(HumanMessage(content=user_input))

    result = llm_with_tools.invoke(messages)
    messages.append(result)
    # if tool required
    if result.tool_calls:
        for i,tool_call in enumerate(result.tool_calls):
            tool_name = result.tool_calls[i]["name"]
            tool_args = result.tool_calls[i]["args"]
            tool_id = result.tool_calls[i]['id']
            # invoking tool 
            tool_result = tools[tool_name].invoke(tool_args)
            messages.append(ToolMessage(content=str(tool_result),tool_call_id=tool_id))


    final_result = llm_with_tools.invoke(messages)
    print(final_result)   