# production_tools.py
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, validator
from typing import Optional, Type
import logging, hashlib, time

logger = logging.getLogger(__name__)

class DatabaseQueryInput(BaseModel):
    """Typed input schema for the enterprise database query tool."""
    query: str = Field(
        description="A read-only SQL SELECT statement. No DDL or DML permitted.",
        min_length=10, max_length=2000
    )
    database: str = Field(
        description="Target database: sales, hr, finance, or analytics",
        pattern="^(sales|hr|finance|analytics)$"
    )
    limit: Optional[int] = Field(
        default=100, ge=1, le=1000,
        description="Maximum rows to return (1--1000)"
    )

    @validator("query")
    def validate_readonly(cls, v: str) -> str:
        """Reject non-SELECT queries at the schema layer."""
        if not v.strip().upper().startswith("SELECT"):
            raise ValueError("Only SELECT queries are permitted")
        forbidden = ["DROP","DELETE","INSERT","UPDATE","CREATE","ALTER","EXEC"]
        if any(kw in v.upper() for kw in forbidden):
            raise ValueError("Forbidden SQL keyword detected in query")
        return v


class ProductionDatabaseTool(BaseTool):
    """Enterprise database query tool with full production hardening."""
    name: str = "query_enterprise_database"
    description: str = (
        "Execute a read-only SQL SELECT query against the enterprise data warehouse. "
        "Supported databases: sales, hr, finance, analytics. Maximum 1000 rows. "
        "Use this tool when you need specific data from structured enterprise records."
    )
    args_schema: Type[BaseModel] = DatabaseQueryInput

    def _run(self, query: str, database: str, limit: int = 100) -> str:
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:12]
        logger.info("tool_call", extra={
            "tool": self.name, "database": database,
            "query_hash": query_hash, "limit": limit
        })
        try:
            # Production: use async connection pool, set statement timeout
            result = self._execute_safe(query, database, limit)
            logger.info("tool_success", extra={"rows": len(result)})
            return self._format_result(result)
        except Exception as e:
            logger.error("tool_error", extra={"error": str(e)})
            return f"Query failed: {e}. Verify SQL syntax and permissions."

    def _execute_safe(self, query, database, limit):
        """Production: replace with async pool + 5s statement timeout."""
        return [{"example": "row"}]

    def _format_result(self, rows) -> str:
        if not rows:
            return "Query returned no results."
        return "\n".join(str(r) for r in rows[:100])
