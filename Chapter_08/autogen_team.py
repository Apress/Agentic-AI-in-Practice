# autogen_team.py
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import (
    TextMentionTermination, MaxMessageTermination)
from autogen_ext.models.openai import OpenAIChatCompletionClient

client = OpenAIChatCompletionClient(model="gpt-4o")
researcher = AssistantAgent(
    "researcher", model_client=client, tools=[web_search],
    system_message="Research the company; cite a URL each.")
reviewer = AssistantAgent(
    "reviewer", model_client=client,
    system_message="Check every claim. Reply APPROVE when all "
                   "remaining claims are supported.")

stop = (TextMentionTermination("APPROVE")
        | MaxMessageTermination(10))          # hard ceiling
team = RoundRobinGroupChat([researcher, reviewer],
                           termination_condition=stop)

async def main():
    result = await team.run(task="Profile Acme Robotics.")
    print(result.messages[-1].content)

asyncio.run(main())
