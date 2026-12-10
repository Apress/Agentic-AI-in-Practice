# graph_rag_extraction.py
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List
import json

class Entity(BaseModel):
    name: str
    entity_type: str  # PERSON, ORG, PRODUCT, REGULATION, CONCEPT
    description: str

class Relationship(BaseModel):
    source:     str
    relation:   str
    target:     str
    confidence: float = Field(ge=0.0, le=1.0)

class ExtractionResult(BaseModel):
    entities:      List[Entity]
    relationships: List[Relationship]

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Extract entities and relationships from the provided text. "
     "Return valid JSON matching this schema exactly: "
     "{\"entities\": [{\"name\": str, \"entity_type\": str, "
     "\"description\": str}], "
     "\"relationships\": [{\"source\": str, \"relation\": str, "
     "\"target\": str, \"confidence\": float}]}. "
     "Focus on factual, verifiable relationships only. "
     "Confidence should reflect your certainty in the relationship."),
    ("human", "Text: {text}")
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

async def extract_knowledge_graph(chunk_text: str) -> ExtractionResult:
    """Extract entities and relationships from a document chunk."""
    chain = EXTRACTION_PROMPT | llm
    try:
        result = await chain.ainvoke({"text": chunk_text[:2000]})
        data   = json.loads(result.content)
        return ExtractionResult(**data)
    except (json.JSONDecodeError, ValueError):
        return ExtractionResult(entities=[], relationships=[])
