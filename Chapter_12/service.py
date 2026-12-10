# service.py
import uuid
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from arq import create_pool          # Redis-backed job queue
from arq.connections import RedisSettings

app = FastAPI()

class TaskIn(BaseModel):
    goal: str
    idempotency_key: str | None = None

@app.post("/tasks", status_code=202)
async def submit(t: TaskIn, user=Depends(auth)):
    run_id = t.idempotency_key or str(uuid.uuid4())
    if await jobs_db.exists(run_id):            # safe retry
        return {"run_id": run_id}
    await jobs_db.create(run_id, user.id, status="queued")
    pool = await create_pool(RedisSettings())
    await pool.enqueue_job("run_agent", run_id, t.goal, user.id,
                           _job_id=run_id)
    return {"run_id": run_id}

@app.get("/tasks/{run_id}")
async def status(run_id: str, user=Depends(auth)):
    job = await jobs_db.get(run_id, owner=user.id)
    if not job:
        raise HTTPException(404)
    return job          # status, partial results, final answer

# worker.py -- any replica can resume any run
async def run_agent(ctx, run_id: str, goal: str, user_id: str):
    cfg = {"configurable": {"thread_id": run_id,
                            "user_id": user_id}}
    graph = ctx["graph"]          # compiled with checkpointer
    snap = await graph.aget_state(cfg)
    inputs = None if snap.values else {"goal": goal}  # resume?
    await jobs_db.update(run_id, status="running")
    result = await graph.ainvoke(inputs, cfg)
    await jobs_db.update(run_id, status="done", result=result)
