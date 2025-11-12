"""Use OpenAI GPT to anonymize the reviews in the simulation seeds."""

from typing import Optional
import argparse
import asyncio
import json
import os
import time

from dotenv import find_dotenv
from dotenv import load_dotenv
from sklearn.metrics import auc
from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_random_exponential
import openai
import tqdm

SYSTEM_MESSAGE_v1 = "You're a helpful assistant." ""
PROMPT_v1 = """You're tasked with anonymizing specific product models, brand names, and proprietary features in the customer review below. If you identify them, either:

1. Replace them with generic terms such as "the product", "the model", or "the company".
2. Remove them if it makes the sentence more natural.

Instructions:

- Keep terms if they are part of common phrases or descriptions that have entered general usage (e.g., Gore-Tex, Kevlar, Swiss Army knife).
- Do not change phrases other than specific terms related to brands/models/features. Do not revise the original text.
- Your response should only contain a review text. No additional comments or alterations.

----

Product Title: {title}
Category: {category}

Review:
{text}"""


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
async def call_api(
    client: openai.AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    review_id: str,
    seed: dict,
    model_name: str,
    random_seed: Optional[int] = 0,
) -> str:
    text = seed["review"]["text"]
    try:
        title = seed["item"]["title"]
    except:
        title = "Unknown"
    category = seed.get("category", [])
    if len(category) == 0:
        category = "n/a"
    else:
        category = " > ".join(category)

    async with semaphore:
        try:
            raw_response = await client.chat.completions.with_raw_response.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_MESSAGE_v1},
                    {
                        "role": "user",
                        "content": PROMPT_v1.format(
                            title=title, category=category, text=text
                        ),
                    },
                ],
                temperature=0,
                seed=random_seed,
            )
            response_headers = raw_response.headers
            remaining_requests = int(response_headers["x-ratelimit-remaining-requests"])
            total_requests = int(response_headers["x-ratelimit-limit-requests"])
            remaining_tokens = int(response_headers["x-ratelimit-remaining-tokens"])
            total_tokens = int(response_headers["x-ratelimit-limit-tokens"])
            remaining_req_pct = remaining_requests / total_requests
            remaining_tok_pct = remaining_tokens / total_tokens
            # print(remaining_requests, total_requests, remaining_req_pct)
            if (
                remaining_req_pct < 0.05 or remaining_tok_pct < 0.05
            ):  # if only ~10% remain
                wait_time = float(
                    response_headers.get("x-ratelimit-reset-requests", 60)
                )
                tqdm.tqdm.write(f"Low remaining capacity. Wait for {wait_time} secs")
                await asyncio.sleep(wait_time)  # wait to avoid hitting the rate limit
            response = raw_response.parse()
        except Exception as e:
            tqdm.tqdm.write(f"Retrying... (Exception: {e})")
            raise Exception(f"API call failed: {e}")
    return (review_id, text, response.choices[0].message.content.strip())


async def process_seeds(
    client: openai.AsyncOpenAI,
    seeds: list[dict],
    model_name: str,
    random_seed: int,
    num_paralell_calls: int = 100,
) -> list[dict]:
    async def wrap_awaitable_task(i, task):
        return i, await task

    semaphore = asyncio.Semaphore(num_paralell_calls)

    tasks = [
        call_api(client, semaphore, seed["review_id"], seed, model_name, random_seed)
        for seed in seeds
    ]  # Create a task for each text
    print(f"Created {len(tasks)} tasks")

    _tasks = [wrap_awaitable_task(i, task) for i, task in enumerate(tasks)]
    _responses = [
        await _task
        for _task in tqdm.tqdm(asyncio.as_completed(_tasks), total=len(_tasks))
    ]
    responses = [
        response for _, response in sorted(_responses, key=lambda item: item[0])
    ]
    return responses


async def main(args):
    _ = load_dotenv(find_dotenv())
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = openai.AsyncOpenAI(api_key=openai_api_key)

    # Load the input file
    with open(args.path_input, "r") as f:
        seeds = [json.loads(line) for line in f]
    print(f"Loaded {len(seeds)} seeds from {args.path_input}")

    print(f"Anonymizing {len(seeds)} reviews")

    start_time = time.time()
    results = await process_seeds(client, seeds, args.openai_model_name, args.seed)
    rid2text = {r[0]: r[-1] for r in results}
    print(f"Done. Elapsed time: {time.time() - start_time:.2f}s")

    NUM_EXAMPLES = 5
    for seed in seeds:
        seed["review"]["original_text"] = seed["review"]["text"]
        seed["review"]["text"] = rid2text[seed["review_id"]]
        if NUM_EXAMPLES > 0:  # show some examples
            if seed["review"]["original_text"].replace(" ", "") != seed["review"][
                "text"
            ].replace(" ", ""):
                print(f"O: {seed['review']['original_text']}")
                print(f"A: {seed['review']['text']}")
                print()
                NUM_EXAMPLES -= 1

    # Save the output file (.jsonl)
    print(f"Saving the results to {args.path_output}")
    with open(args.path_output, "w") as f:
        for seed in seeds:
            f.write(json.dumps(seed) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input",
        dest="path_input",
        type=str,
        required=True,
        help="Path to the input file (.jsonl)",
    )
    parser.add_argument(
        "--openai-model-name",
        default="gpt-4o-mini-2024-07-18",
        help="OpenAI model name",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=str,
        required=True,
        help="Path to the output file (.jsonl)",
    )
    args = parser.parse_args()

    asyncio.run(main(args))
