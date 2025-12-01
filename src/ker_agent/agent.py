import asyncio
from asyncio import TaskGroup
from dataclasses import dataclass
from litellm import acompletion
import re

@dataclass(frozen=True)
class Response:
    response: str
    attempts: int
    cost: float
    reasoning_red_flags: int
    format_red_flags: int

@dataclass
class Maker:
    """Maker samples a model with the same prompt and chooses the response that won by k votes"""
    model: str
    prompt: str
    system_prompt: str
    k: int = 3
    temperature: float = 0.0
    validation_regex: str | None = None
    max_concurrent: int = 3
    max_attempts: int = 100
    max_reasoning_tokens: int = 750
    
    def __post_init__(self):
        self._lock = asyncio.Lock()
        self._attempts = 0
        self._responses = dict()
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._cost = 0.0
        self._reasoning_red_flags = 0
        self._format_red_flags = 0
        if self.validation_regex:
            self._regex = re.compile(self.validation_regex)
    
    async def single_response(self):
        async with self._semaphore:
            result = await acompletion(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.prompt}
                ],
                temperature=self.temperature
            )
        content = result.choices[0].message.content
        
        async with self._lock:
            self._attempts += 1
            self._cost += result.usage.cost
        
        # RED FLAG: too many reasoning tokens indicates "stuck loop" response
        if result.usage.completion_tokens_details.reasoning_tokens >= self.max_reasoning_tokens:
            async with self._lock:
                self._reasoning_red_flags += 1
            return

        # RED FLAG: did not adhere to formatting instructions which are correlated with wrong answers
        if self.validation_regex and not self._regex.match(content):
            async with self._lock:
                self._format_red_flags += 1
            return

        # only save non-red flagged responses
        async with self._lock:
            self._responses[content] = self._responses.get(content) or 0
            self._responses[content] += 1

    def winning_response(self) -> str | None:
        # Return immediately when count reaches k
        for response, count in self._responses.items():
            if count >= self.k:
                return response
        return None

    class TerminateTaskGroup(Exception):
        """Exception raised to terminate a task group."""

    async def force_terminate_task_group(self):
        """Used to force termination of a task group."""
        raise Maker.TerminateTaskGroup()

    async def start(self) -> Response | None:
        response: Response | None = None
        try:
            async with TaskGroup() as group:
                while True:
                    group.create_task(self.single_response())
                    await asyncio.sleep(0.01) # rate limit outbound requests
                    async with self._lock:
                        response = Response(
                            response=self.winning_response(),
                            attempts=self._attempts,
                            cost=self._cost,
                            reasoning_red_flags=self._reasoning_red_flags,
                            format_red_flags=self._format_red_flags)
                        
                        # send at least k requests before checking for winner, stop at 100 attempts
                        if self._attempts >= self.k and (self._attempts >= self.max_attempts or response.response is not None):
                            group.create_task(self.force_terminate_task_group())
                            break

                        # once we've sent at least one response with temperature 0, set the rest to 0.1 to promote diversity
                        self.temperature = 0.1
        
        except* Maker.TerminateTaskGroup:
            pass
        return response