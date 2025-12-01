# KER Agent

A Python agent for sampling language models and choosing responses based on voting.

## Installation

```bash
uv sync
```

## Running Tests

To run the tests, use uv:

```bash
uv run pytest
```

Or for verbose output:

```bash
uv run pytest -v
```

Or to run with coverage:

```bash
uv run pytest --cov=src.ker_agent --cov-report=html
```

## Test Structure

- `tests/test_agent.py` - Contains unit and integration tests for the Maker class
- `tests/conftest.py` - Shared pytest configuration and fixtures

## Test Coverage

The tests cover:

1. Unit tests for `single_response` method:
   - Successful response handling
   - Red flag conditions (reasoning tokens, format validation)
   - Cost accumulation
   - Response storage

2. Unit tests for `winning_response` method:
   - Winner selection when count reaches k
   - No winner case

3. Unit tests for `start` method:
   - Normal operation with winning response
   - Termination after max attempts
   - Temperature adjustment
   - TaskGroup management

4. Integration tests:
   - Complete flow with mocked acompletion
   - Concurrency handling
   - Edge cases

## Mocking Strategy

The tests use `unittest.mock.patch` to mock the `litellm.acompletion` function, allowing for:
- Controlled responses from the LLM
- Simulation of different scenarios
- Avoiding actual API calls
- Verification of function calls

## Benchmark Script

The project includes a benchmark script to measure the performance of the KER Agent:

```bash
uv run python scripts/benchmark.py
```

The script accepts several command-line arguments:

- `--iterations`: Number of iterations to run (default: 10)
- `--concurrency`: Number of concurrent requests (default: 3)
- `--task`: Task to benchmark (default: "Explain quantum computing in simple terms")

Example with custom parameters:

```bash
uv run python scripts/benchmark.py --iterations 20 --concurrency 5 --task "Write a short poem about programming"
```