# llm_gateway.py
import hashlib, json
from pydantic import BaseModel, ValidationError

class BudgetExceeded(Exception): ...

class Gateway:
    def __init__(self, small, large, cache, sem_cache, ledger):
        self.small, self.large = small, large
        self.cache = cache            # exact cache (Redis)
        self.sem = sem_cache          # semantic cache (vectors)
        self.ledger = ledger          # per-tenant spend

    def _key(self, msgs: list, schema: type) -> str:
        raw = json.dumps([msgs, schema.__name__],
                         sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    async def call(self, tenant: str, msgs: list,
                   schema: type[BaseModel], cacheable=True):
        if self.ledger.remaining(tenant) <= 0:
            raise BudgetExceeded(tenant)
        key = self._key(msgs, schema)
        if cacheable and (hit := await self.cache.get(key)):
            return schema.model_validate_json(hit)
        if cacheable and (hit := await self.sem.lookup(
                msgs[-1]["content"], threshold=0.97)):
            return schema.model_validate_json(hit)
        out, cost = await self._cascade(msgs, schema)
        self.ledger.charge(tenant, cost)
        if cacheable:
            await self.cache.set(key, out.model_dump_json(),
                                 ex=3600)
        return out

    async def _cascade(self, msgs, schema):
        try:
            r = await self.small.ainvoke(msgs, schema=schema)
            if getattr(r.parsed, "confidence", 1.0) >= 0.8:
                return r.parsed, r.cost
            cost0 = r.cost
        except ValidationError:
            cost0 = 0.0             # invalid output: escalate
        r = await self.large.ainvoke(msgs, schema=schema)
        return r.parsed, cost0 + r.cost
