from dotenv import load_dotenv
import os

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch

class Source(BaseModel):
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    answer: str = Field(description="The answer to the question")
    sources: list[Source] = Field(description="The sources of the information")

tools = [TavilySearch(max_results=3)]

llm = ChatOllama(temperature=0, model="qwen3:4b-instruct")

agent = create_agent(model = llm, tools = tools, response_format = AgentResponse)

def main():
    print("Hello from search.py!")
    result = agent.invoke({"messages": [HumanMessage(content="Vagas de emprego android developer híbrido no porto ou aveiro")]})
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()