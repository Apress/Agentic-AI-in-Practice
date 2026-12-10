# research_assistant_api.py
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
import time, logging

app    = FastAPI(title="AI Research Assistant", version="2.0.0")
logger = logging.getLogger(__name__)

class ResearchRequest(BaseModel):
    question:       str
    max_iterations: int = 6

class ResearchResponse(BaseModel):
    answer:      str
    sources:     list
    latency_ms:  float
    cost_usd:    float
    iterations:  int

@app.post("/v1/research", response_model=ResearchResponse)
async def research_endpoint(
    request:      ResearchRequest,
    x_user_id:    str = Header(default="anonymous"),
    x_session_id: str = Header(default=None),
):
    """Research endpoint with full production instrumentation."""
    session_id = x_session_id or f"s-{int(time.time())}"

    try:
        executor = build_production_agent(session_id, x_user_id)
        result   = await invoke_with_cost_tracking(executor, request.question)
        steps    = result.get("intermediate_steps", [])

        logger.info("research_complete", extra={
            "user_id":    x_user_id,
            "iterations": len(steps),
            "cost_usd":   result.get("cost_usd", 0.0),
            "latency_ms": result.get("latency_ms", 0.0),
        })

        return ResearchResponse(
            answer=result["output"],
            sources=[str(a.tool) for a, _ in steps],
            latency_ms=result.get("latency_ms", 0.0),
            cost_usd=result.get("cost_usd", 0.0),
            iterations=len(steps)
        )
    except TimeoutError:
        raise HTTPException(
            503, "Research query timed out. Try a more specific question."
        )
    except Exception as e:
        logger.error("research_endpoint_error",
                     extra={"error": str(e), "user": x_user_id})
        raise HTTPException(500, "Research service temporarily unavailable.")

@app.get("/health")
async def health_check():
    """Kubernetes liveness probe endpoint."""
    return {"status": "healthy", "version": "2.0.0"}
