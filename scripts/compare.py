import sys
import asyncio
import os
from litellm import acompletion

###
### Make sure the correct litellm environment variable is exported, like OPENROUTER_API_KEY before running this script
### 
### This script compares sampled vs non-sampled responses for the same prompt and model

# Add the src directory to the path so we can import the agent
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from ker_agent.agent import Maker

async def main():
    prompts = {
        # "books": {
        #     "prompt": '''
        #     Answer the following question.   The following paragraphs each describe a set of three objects arranged in a fixed order. The statements are logically consistent within each paragraph. On a shelf, there are three books: a blue book, an orange book, and a red book. The blue book is the rightmost. The orange book is the leftmost. Options: (A) The blue book is the second from the left (B) The orange book is the second from the left (C) The red book is the second from the left  Then, provide the final answer in the format: "Answer: (A)".
        #     ''',
        #     "expected_answer": "(C)"
        # },
        # "tractor": {
        #     "prompt": '''
        #     Answer the following question.   The following paragraphs each describe a set of three objects arranged in a fixed order. The statements are logically consistent within each paragraph. On a shelf, there are three books: a black book, an orange book, and a blue book. The blue book is to the right of the orange book. The orange book is to the right of the black book. Options: (A) The black book is the second from the left (B) The orange book is the second from the left (C) The blue book is the second from the left  Then, provide the final answer in the format: "Answer: (A)".
        #     ''',
        #     "expected_answer": "(B)"
        # },
        "eggs": {
            "prompt": '''
            Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with 4933828. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market? Provide the answer like "Answer: (1000)"
            ''',
            "expected_answer": "-9867630"
        }
    }
    
    # Process each prompt
    for prompt_name, prompt_data in prompts.items():
        print(f"Processing prompt: {prompt_name}")
        print(f"Prompt: {prompt_data['prompt'].strip()}")
        print(f"Expected answer: {prompt_data['expected_answer']}")
        
        # Get response from acompletion directly
        print("Calling acompletion directly...")
        direct_response = await acompletion(
            model="openrouter/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt_data['prompt']}],
            temperature=0.0
        )
        direct_result = direct_response.choices[0].message.content
        print(f"Direct acompletion response: {direct_result}")
        
        # Get response from Maker
        print("Calling Maker...")
        m = Maker(
            model="openrouter/gpt-oss-20b",
            prompt=prompt_data['prompt'],
            system_prompt="",
            validation_regex=r'Answer: \([A-Z0-9a-z]\)'
            )
        maker_response = await m.start()
        print(f"Maker response: {maker_response}")
        
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(main())