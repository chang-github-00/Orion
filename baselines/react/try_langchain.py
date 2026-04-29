from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent, load_tools
from langchain_openai import ChatOpenAI

from langchain.chat_models import init_chat_model
import os

os.environ["ANTHROPIC_API_KEY"] = os.getenv("ANTHROPIC_API_KEY")


llm = init_chat_model("claude-sonnet-4-5-20250929", model_provider="anthropic")
tools = load_tools(
    ["arxiv"],
)
prompt = hub.pull("hwchase17/react")

print(tools)
agent = create_react_agent(llm, tools, prompt)
print(prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke(
    {
        "input": "What's the paper 1605.08386 about?",
    }
)