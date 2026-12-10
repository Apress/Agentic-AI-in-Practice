# hybrid_memory.py
from langchain.memory import (CombinedMemory,
                              ConversationSummaryBufferMemory,
                              ConversationEntityMemory)
from langchain_openai import ChatOpenAI
from langchain_community.chat_message_histories import RedisChatMessageHistory
import os

def build_production_memory(session_id: str, user_id: str):
    """
    Three-layer hybrid memory:
    - Redis-backed message history (persistence across restarts)
    - Summary buffer (bounds context cost, 2000-token verbatim window)
    - Entity memory (tracks named entities across conversation turns)
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    message_history = RedisChatMessageHistory(
        session_id=f"{user_id}:{session_id}",
        url=os.getenv("REDIS_URL", "redis://localhost:6379"),
        ttl=604800  # 7-day TTL; adjust per retention policy
    )
    summary = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=2000,
        chat_memory=message_history,
        memory_key="chat_history",
        return_messages=True
    )
    entities = ConversationEntityMemory(
        llm=llm,
        memory_key="entities",
        return_messages=False
    )
    return CombinedMemory(memories=[summary, entities])
