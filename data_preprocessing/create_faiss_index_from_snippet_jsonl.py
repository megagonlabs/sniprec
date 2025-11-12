"""Create a FAISS index from a jsonl.gz file containing snippets."""

from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import json
import pickle
import time

from sentence_transformers import SentenceTransformer
import faiss


def main(args):
    # Load the snippet dataa
    with gzip.open(args.path_input, "rt") as f:
        snippets = [json.loads(line) for line in f]
    ## sort by its id
    snippets = sorted(snippets, key=lambda x: x["id"])
    print(f"Loaded {len(snippets)} snippets from {args.path_input}")

    if "business_id" in snippets[0]:
        item_field = "business_id"
    elif "item_id" in snippets[0]:
        item_field = "item_id"
    else:
        raise ValueError("Unknown item ID field in the snippet")

    # Load the embedding model
    print(f"Loading a SentenceTransformer model: {args.model_name}")
    encoder = SentenceTransformer(args.model_name)

    # Embed all snippets
    print("Embedding snippets")
    texts = [snippet["prop"]["Proposition"] for snippet in snippets]
    snippet_ids = [snippet["id"] for snippet in snippets]
    embeddings = encoder.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Create the FAISS index
    print("Creating the FAISS index")
    start_time = time.time()
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    print(f"Done. Time taken: {time.time() - start_time:.2f}s")

    # Save the FAISS index
    print(f"Saving the FAISS index to {args.path_output}")
    faiss.write_index(index, str(args.path_output))

    # Save the snippet IDs
    path_ids = args.path_output.with_suffix(".snippet_ids.pkl")
    print(f"Saving the snippet IDs to {path_ids}")
    with open(path_ids, "wb") as f:
        pickle.dump(snippet_ids, f)

    # Extract mappings between snippet IDs and business_ids/review_ids
    sid2rids = {snippet["id"]: snippet["review_id"] for snippet in snippets}
    sid2iids = {snippet["id"]: snippet[item_field] for snippet in snippets}
    iid2sids = defaultdict(list)
    rid2sids = defaultdict(list)
    for snippet in snippets:
        for iid in snippet[item_field]:
            iid2sids[iid].append(snippet["id"])
        for rid in snippet["review_id"]:
            rid2sids[rid].append(snippet["id"])

    # Save mappings
    path_sid2rids = args.path_output.with_suffix(".sid2rids.pkl")
    print(f"Save sid2rids to {path_sid2rids}")
    with open(path_sid2rids, "wb") as f:
        pickle.dump(sid2rids, f)
    path_sid2iids = args.path_output.with_suffix(".sid2iids.pkl")
    print(f"Save sid2iids to {path_sid2iids}")
    with open(path_sid2iids, "wb") as f:
        pickle.dump(sid2iids, f)
    path_iid2sids = args.path_output.with_suffix(".iid2sids.pkl")
    print(f"Save iid2sids to {path_iid2sids}")
    with open(path_iid2sids, "wb") as f:
        pickle.dump(iid2sids, f)
    path_rid2sids = args.path_output.with_suffix(".rid2sids.pkl")
    print(f"Save rid2sids to {path_rid2sids}")
    with open(path_rid2sids, "wb") as f:
        pickle.dump(rid2sids, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input",
        dest="path_input",
        type=Path,
        default="data/yelp_philadelphia/split-v1/snippets-v0.jsonl.gz",
        help="Path to the input jsonl.gz file containing snippets",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        default="BAAI/bge-base-en-v1.5",
        help="Name of the SentenceTransformer model",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1024, help="Batch size for encoding snippets"
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=Path,
        default="data/yelp_philadelphia/split-v1/snippets-v0.faiss",
        help="Path to the output FAISS index file",
    )
    args = parser.parse_args()
    main(args)
