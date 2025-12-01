#!/usr/bin/env python3
"""
Benchmark script for the KER Agent.

This script runs performance benchmarks on the KER Agent to measure:
- Response time
- Accuracy of responses
- Cost efficiency
- Concurrency handling
"""

import argparse
import asyncio
import time
from typing import List
import sys
import os

# Add the src directory to the path so we can import the agent
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ker_agent.agent import Maker


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Benchmark the KER Agent")
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of iterations to run (default: 10)"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Number of concurrent requests (default: 3)"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Explain quantum computing in simple terms",
        help="Task to benchmark (default: 'Explain quantum computing in simple terms')"
    )
    return parser.parse_args()


async def run_benchmark(agent: Maker, task: str, iterations: int, concurrency: int):
    """Run the benchmark test."""
    print(f"Running benchmark with {iterations} iterations and {concurrency} concurrent requests")
    print(f"Task: {task}")
    print("-" * 50)
    
    start_time = time.time()
    results = []
    
    # Run iterations
    for i in range(iterations):
        print(f"Iteration {i+1}/{iterations}")
        iteration_start = time.time()
        
        try:
            response = await agent.start(task, k=concurrency)
            iteration_time = time.time() - iteration_start
            results.append({
                "iteration": i+1,
                "time": iteration_time,
                "success": response is not None,
                "response": response
            })
            print(f"  Time: {iteration_time:.2f}s, Success: {response is not None}")
        except Exception as e:
            iteration_time = time.time() - iteration_start
            results.append({
                "iteration": i+1,
                "time": iteration_time,
                "success": False,
                "error": str(e)
            })
            print(f"  Time: {iteration_time:.2f}s, Error: {e}")
    
    total_time = time.time() - start_time
    successful_runs = sum(1 for r in results if r["success"])
    
    print("-" * 50)
    print("BENCHMARK RESULTS")
    print("-" * 50)
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per iteration: {total_time/iterations:.2f}s")
    print(f"Successful runs: {successful_runs}/{iterations}")
    print(f"Success rate: {successful_runs/iterations*100:.1f}%")
    
    return results


async def main():
    """Main function to run the benchmark."""
    args = parse_args()
    
    # Initialize the agent
    agent = Maker(model="gpt-4o-mini")  # Using a default model
    
    # Run the benchmark
    results = await run_benchmark(agent, args.task, args.iterations, args.concurrency)
    
    # Optionally save results to a file
    save_results = input("Save results to file? (y/n): ").lower().strip()
    if save_results == 'y':
        filename = f"benchmark_results_{int(time.time())}.txt"
        with open(filename, 'w') as f:
            f.write("KER Agent Benchmark Results\n")
            f.write("=" * 30 + "\n")
            for result in results:
                f.write(f"Iteration {result['iteration']}: {result['time']:.2f}s, Success: {result['success']}\n")
        print(f"Results saved to {filename}")


        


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

if __name__ == "__main__":
    asyncio.run(main())

    async def main():
    m = Maker(
        model="openrouter/gpt-oss-20b",
        prompt=prompt,
        system_prompt="Answer concisely in the format of `Answer: (A)`",
        validation_regex=r'Answer: \([A-Za-z0-9]\)'
        )
    response = await m.start()
    print(response)

if __name__ == "__main__":
    asyncio.run(main())