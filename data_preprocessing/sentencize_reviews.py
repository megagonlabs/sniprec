"""Split reviews into sentences using spaCy's sentencizer."""

from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import json
import uuid
import time
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm
import spacy
import pandas as pd


def process_texts_chunk(chunk):
    """Process a chunk of texts and return a sentences dict."""
    nlp = spacy.load("en_core_web_sm", exclude=["ner"])
    sentences = {}
    total = len(chunk)
    if total == 0:
        return sentences
    start_time = time.time()
    progress_interval = max(1, total // 10)  # Every 10%
    for i, (text, rids) in enumerate(chunk, start=1):
        for sent in nlp(text).sents:
            sent = sent.text.strip()
            if sent not in sentences:
                sentences[sent] = {
                    "id": str(uuid.uuid4()),
                    "review_id": [],
                    "text": sent,
                }
            sentences[sent]["review_id"] += rids
        if i == 1 or i % progress_interval == 0 or i == total:
            elapsed = time.time() - start_time
            progress = i / total
            eta = elapsed / progress - elapsed if progress > 0 else 0
            print(f"Progress: {progress:.1%} | Elapsed: {elapsed:.2f}s | ETA: {eta:.2f}s")
    return sentences


def main(args):
    # Load reviews
    reviews = pd.read_parquet(args.path_reviews)
    if "review_id" in reviews.columns:
        reviews = reviews.reset_index().set_index("review_id")
    print(f"Read {len(reviews)} reviews from {args.path_reviews}")

    text2rids = defaultdict(list)
    for rid, row in tqdm(reviews.iterrows(), total=len(reviews), desc="Reading texts"):
        text2rids[row["text"].strip()].append(rid)

    texts = sorted(list(set(reviews["text"])))
    sentences = {}  # sentence -> sentence info
    batch = [(text, text2rids[text]) for text in texts]

    # Split batch into 10 chunks
    num_processes = args.workers
    chunk_size = len(batch) // num_processes + 1
    chunks = [batch[i : i + chunk_size] for i in range(0, len(batch), chunk_size)]

    # Process chunks in parallel
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [executor.submit(process_texts_chunk, chunk) for chunk in chunks]
        for future in futures:
            chunk_sentences = future.result()
            for sent, info in chunk_sentences.items():
                if sent not in sentences:
                    sentences[sent] = info
                else:
                    sentences[sent]["review_id"].extend(info["review_id"])

    # Deduplicate review_id and assign business_id
    for sent_info in sentences.values():
        sent_info["review_id"] = sorted(list(set(sent_info["review_id"])))
        sent_info["item_id"] = []
        for rid in sent_info["review_id"]:
            sent_info["item_id"].append(reviews.loc[rid, "item_id"])

    # Write to file
    print(f"Writing {len(sentences)} sentences to {args.path_output}")
    with gzip.open(args.path_output, "wt") as f:
        for sent_info in sorted(sentences.values(), key=lambda x: x["id"]):
            f.write(json.dumps(sent_info) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r",
        "--reviews",
        dest="path_reviews",
        default="data/yelp_philadelphia/split-v1/reviews.parquet",
        type=Path,
        help="Path to the reviews file",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        default="data/yelp_philadelphia/split-v1/sentences-v1.jsonl.gz",
        type=Path,
        help="Path to the output file (jsonl.gz)",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=10,
        help="Number of worker processes to use",
    )
    args = parser.parse_args()
    main(args)
