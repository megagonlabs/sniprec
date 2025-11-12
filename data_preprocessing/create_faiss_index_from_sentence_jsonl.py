"""Create a FAISS index from a jsonl file containing sentences (for baseline)."""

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
    # Load the sentence dataa
    with gzip.open(args.path_input, "rt") as f:
        sentences = [json.loads(line) for line in f]
    ## sort by its id
    sentences = sorted(sentences, key=lambda x: x["id"])
    print(f"Loaded {len(sentences)} sentences from {args.path_input}")

    # Load the embedding model
    print(f"Loading a SentenceTransformer model: {args.model_name}")
    encoder = SentenceTransformer(args.model_name)

    # Embed all sentences
    print("Embedding sentences")
    texts = [sentence["text"] for sentence in sentences]
    sentence_ids = [sentence["id"] for sentence in sentences]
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
    index = faiss.IndexFlatIP(embeddings.shape[1])  # type: ignore
    index.add(embeddings)  # type: ignore
    print(f"Done. Time taken: {time.time() - start_time:.2f}s")

    # Save the FAISS index
    print(f"Saving the FAISS index to {args.path_output}")
    faiss.write_index(index, str(args.path_output))

    # Save the sentence IDs
    path_ids = args.path_output.with_suffix(".sentence_ids.pkl")
    print(f"Saving the sentence IDs to {path_ids}")
    with open(path_ids, "wb") as f:
        pickle.dump(sentence_ids, f)

    # Extract mappings between sentence IDs and business_ids/review_ids
    sid2rids = {sentence["id"]: sentence["review_id"] for sentence in sentences}
    sid2iids = {sentence["id"]: sentence["item_id"] for sentence in sentences}
    iid2sids = defaultdict(list)
    rid2sids = defaultdict(list)
    for sentence in sentences:
        for iid in sentence["item_id"]:
            iid2sids[iid].append(sentence["id"])
        for rid in sentence["review_id"]:
            rid2sids[rid].append(sentence["id"])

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
        default="data/yelp_philadelphia/split-v1/sentences-v1.jsonl.gz",
        help="Path to the input jsonl.gz file containing sentences",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        default="BAAI/bge-base-en-v1.5",
        help="Name of the SentenceTransformer model",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1024, help="Batch size for encoding sentences"
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=Path,
        default="data/yelp_philadelphia/split-v1/sentences-v1.faiss",
        help="Path to the output FAISS index file",
    )
    args = parser.parse_args()
    main(args)
