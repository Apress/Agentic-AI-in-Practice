# resilience.py
from tenacity import (retry, stop_after_attempt, wait_exponential_jitter,
                      retry_if_exception_type, before_sleep_log)
import logging, time
from functools import wraps

logger = logging.getLogger(__name__)

class CircuitBreaker:
    """Half-open circuit breaker for LLM provider calls."""
    def __init__(self, failure_threshold: int = 5,
                 recovery_timeout: int = 60):
        self.failures          = 0
        self.failure_threshold = failure_threshold
        self.recovery_timeout  = recovery_timeout
        self.last_failure_time = 0.0
        self.state             = "CLOSED"  # CLOSED | OPEN | HALF_OPEN

    def __call__(self, func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            if self.state == "OPEN":
                if time.time() - self.last_failure_time > self.recovery_timeout:
                    self.state = "HALF_OPEN"
                else:
                    raise RuntimeError("Circuit OPEN: provider unavailable")
            try:
                result = await func(*args, **kwargs)
                if self.state == "HALF_OPEN":
                    self.state = "CLOSED"
                    self.failures = 0
                    logger.info("circuit_recovered")
                return result
            except Exception as e:
                self.failures += 1
                self.last_failure_time = time.time()
                if self.failures >= self.failure_threshold:
                    self.state = "OPEN"
                    logger.error("circuit_opened", extra={"error": str(e)})
                raise
        return wrapper

openai_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=60)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=60),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
    before_sleep=before_sleep_log(logger, logging.WARNING)
)
@openai_breaker
async def resilient_llm_call(chain, inputs: dict) -> dict:
    """LLM call with retry, circuit breaker, and structured logging."""
    return await chain.ainvoke(inputs)
