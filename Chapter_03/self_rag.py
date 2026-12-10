# self_rag.py
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import json

llm = ChatOpenAI(model="gpt-4o", temperature=0)

RETRIEVAL_DECISION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Determine whether external retrieval is needed to answer this question "
     "accurately. Consider whether the answer requires current, domain-specific, "
     "or proprietary information not in your training data. "
     "Respond with JSON only: "
     "{\"retrieve\": true/false, \"reason\": \"brief explanation\"}"),
    ("human", "Question: {question}")
])

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Assess whether the answer is fully supported by the provided context. "
     "Respond with JSON only: "
     "{\"faithful\": true/false, "
     "\"issues\": [\"list any claims not supported by context\"]}"),
    ("human", "Context: {context}\n\nAnswer: {answer}")
])

async def self_rag_query(question: str, retriever) -> dict:
    """Self-RAG: retrieve only when needed, critique after generation."""
    # Step 1: Retrieval decision
    decision_chain = RETRIEVAL_DECISION_PROMPT | llm
    decision_raw   = await decision_chain.ainvoke({"question": question})
    decision       = json.loads(decision_raw.content)
    should_retrieve = decision.get("retrieve", True)

    if should_retrieve:
        docs    = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
    else:
        context = "Answer from parametric knowledge only."
        docs    = []

    # Step 2: Generate grounded answer
    gen_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the question using the provided context. "
         "If context is insufficient, state this explicitly. "
         "Cite sources using [Source: filename] notation."),
        ("human", "Context: {context}\n\nQuestion: {question}")
    ])
    answer = await (gen_prompt | llm).ainvoke(
        {"context": context, "question": question}
    )

    # Step 3: Faithfulness critique
    if should_retrieve and docs:
        critique_chain = FAITHFULNESS_PROMPT | llm
        critique_raw   = await critique_chain.ainvoke(
            {"context": context, "answer": answer.content}
        )
        faithfulness = json.loads(critique_raw.content)
    else:
        faithfulness = {"faithful": True, "issues": []}

    return {
        "answer":       answer.content,
        "retrieved":    should_retrieve,
        "sources":      [d.metadata.get("source") for d in docs],
        "faithfulness": faithfulness,
        "retrieval_reason": decision.get("reason", "")
    }
