# production_chain.py
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Tiered providers: OpenAI primary, Claude fallback on any error
primary_llm  = ChatOpenAI(model="gpt-4o", temperature=0,
                           request_timeout=30, max_retries=2)
fallback_llm = ChatAnthropic(model="claude-3-5-sonnet-20241022",
                              temperature=0)
llm = primary_llm.with_fallbacks([fallback_llm])

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a precise technical analyst. Answer only from established facts."),
    ("human", "{question}")
])

# Full chain with retry on output parsing failures
chain = (prompt | llm | StrOutputParser()).with_retry(
    retry_if_exception_type=(ValueError,),
    stop_after_attempt=3,
    wait_exponential_jitter=True
)

async def stream_response(question: str):
    """Stream tokens to the client as they are generated."""
    async for chunk in chain.astream({"question": question}):
        print(chunk, end="", flush=True)
