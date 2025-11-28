import asyncio
from asyncio import TaskGroup
from dataclasses import dataclass
from litellm import acompletion
import re
import pprint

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

        


# prompt = '''
# Morisette and Kael were asked to bring fruits. Morisette brought 5 apples and 1994134 oranges, while Kael brought twice the amount of apples and half the number of oranges than Morisette. How many fruits do they have in total?
# '''

prompt = '''
Gene is sewing a quilt out of old souvenir t-shirts. He has one shirt from each vacation he has been on. Every shirt is its own quilt block. Each row is made of blocks from a different year of vacations. He goes on 7821771 vacations a year and has been vacationing since he was 23 years old. He is now 34. How many quilt blocks does he have in total?
'''

prompt = '''
Answer the following question.   The following paragraphs each describe a set of three objects arranged in a fixed order. The statements are logically consistent within each paragraph. On a shelf, there are three books: a blue book, an orange book, and a red book. The blue book is the rightmost. The orange book is the leftmost. Options: (A) The blue book is the second from the left (B) The orange book is the second from the left (C) The red book is the second from the left  Then, provide the final answer in the format: "Answer: (A)".
'''

# prompt = '''
# Imagine there is a building called Bronte tower whose height in feet is the same number as the dewey decimal classification for the Charlotte Bronte book that was published in 1847. Where would this building rank among tallest buildings in New York City, as of August 2024?
# '''


async def main():
    m = Maker(
        model="openrouter/gpt-oss-20b", 
        prompt=prompt,
        system_prompt="Answer concisely in the format of `Answer: (A)`",
        validation_regex=r'Answer: \([A-Za-z0-9]\)'
        )
    response = await m.start()
    print(response)

asyncio.run(main())