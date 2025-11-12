"""Use OpenAI GPT to anonymize the reviews in the simulation seeds dataset."""

from typing import Optional
import argparse
import asyncio
import gzip
import json
import os
import time

from dotenv import find_dotenv
from dotenv import load_dotenv
from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_random_exponential
import openai
import tqdm

SYSTEM_MESSAGE_v1 = "You're a helpful assistant." ""
PROMPT_v1 = """You're tasked with anonymizing specific product models, brand names, and proprietary features in the summary of customer reviews below. If you identify them, either:

1. Replace them with generic terms such as "the product", "the model", or "the company".
2. Remove them if it makes the sentence more natural.

Instructions:

- Keep terms if they are part of common phrases or descriptions that have entered general usage (e.g., Oxford shirt, Cashmere sweater, Mackintosh coat).
- Do not change phrases other than specific terms related to brands/models/features. Do not revise the original text.
- Your response should only contain a review text. No additional comments or alterations.

----

Product Title: {title}
Category: {category}

Review Summary:
{text}"""


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
async def call_api(
    client: openai.AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    item_id: str,
    text: str,
    item: dict,
    model_name: str,
    seed: Optional[int] = 0,
) -> str:
    try:
        title = item["title"]
    except:
        title = "Unknown"
    category = item.get("categories", [])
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
                seed=seed,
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
            ):  # if only ~5% remain
                wait_time = float(
                    response_headers.get("x-ratelimit-reset-requests", 60)
                )
                tqdm.tqdm.write(f"Low remaining capacity. Wait for {wait_time} secs")
                await asyncio.sleep(wait_time)  # wait to avoid hitting the rate limit
            response = raw_response.parse()
        except Exception as e:
            tqdm.tqdm.write("Retrying...")
            raise Exception(f"API call failed: {e}")
    return (item_id, text, response.choices[0].message.content.strip())


async def process_summaries(
    client: openai.AsyncOpenAI,
    summaries: list[dict],
    items: dict[str, dict],
    key: str,
    model_name: str,
    random_seed: int,
    num_paralell_calls: int = 100,
) -> list[dict]:
    async def wrap_awaitable_task(i, task):
        return i, await task

    print(f"Anonymizing {len(summaries)} reviews")
    semaphore = asyncio.Semaphore(num_paralell_calls)

    tasks = [
        call_api(
            client,
            semaphore,
            summary["item_id"],
            summary[key],
            items[summary["item_id"]],
            model_name,
            random_seed,
        )
        for summary in summaries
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
    _ = load_dotenv(find_dotenv(), override=True)
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = openai.AsyncOpenAI(api_key=openai_api_key)

    # Load the input file
    with open(args.path_input, "r") as f:
        summaries = [json.loads(line) for line in f]
    print(f"Loaded {len(summaries)} summaries from {args.path_input}")

    # Load the items file
    items = {}
    with gzip.open(args.path_items, "rt") as f:
        for line in f:
            item = json.loads(line)
            items[item["item_id"]] = item
    print(f"Loaded {len(items)} items from {args.path_items}")

    # Anonymize the reviews
    print(f"Anonymizing {len(summaries)} reviews")
    start_time = time.time()
    for key in ["likes", "dislikes"]:
        results = await process_summaries(
            client, summaries, items, key, args.openai_model_name, args.seed
        )
        iid2text = {r[0]: r[-1] for r in results}

        NUM_EXAMPLES = 5
        for summary in summaries:
            summary[f"original_{key}"] = summary[key]
            summary[key] = iid2text[summary["item_id"]]

            if NUM_EXAMPLES > 0:  # show some examples
                if summary[f"original_{key}"] != summary[key]:
                    print(f"O: {summary[f'original_{key}']}")
                    print(f"A: {summary[key]}")
                    NUM_EXAMPLES -= 1

    print(f"Done. Elapsed time: {time.time() - start_time:.2f}s")
    # Save the output file (.jsonl)
    print(f"Saving the results to {args.path_output}")
    with open(args.path_output, "w") as f:
        for summary in summaries:
            f.write(json.dumps(summary) + "\n")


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
        default="gpt-4.1-mini-2025-04-14",
        help="OpenAI model name",
    )
    parser.add_argument(
        "--items",
        dest="path_items",
        default="data/amazon_clothing/items.filtered-v1.jsonl.gz",
        help="Path to the Amazon clothing items file (.jsonl.gz)",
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
