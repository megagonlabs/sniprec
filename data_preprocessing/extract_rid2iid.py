"""Extract mappings from review IDs to item IDs."""

from collections import defaultdict
import argparse
import pickle

from tqdm import tqdm
import pandas as pd


def main(args):
    # Load the review data
    df = pd.read_parquet(args.path_input)
    print(f"Loaded {len(df)} reviews from {args.path_input}")

    # Extract the mappings
    rid2iid = {}
    iid2rids = defaultdict(list)
    for index, row in tqdm(df.iterrows(), total=len(df)):
        review_id = row["review_id"] if "review_id" in row else index
        rid2iid[review_id] = row["item_id"]
        iid2rids[row["item_id"]].append(review_id)

    # Show a few example for sanity-check
    for rid in list(rid2iid.keys())[:5]:
        print(f"Review ID: {rid}, Item IDs: {rid2iid[rid]}")

    # Save the mappings
    print(
        f"Saving the mappings to {args.path_output_rid2iid} and {args.path_output_iid2rid}"
    )
    with open(args.path_output_rid2iid, "wb") as f:
        pickle.dump(rid2iid, f)
    with open(args.path_output_iid2rid, "wb") as f:
        pickle.dump(iid2rids, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input",
        dest="path_input",
        default="data/amazon_books/reviews.parquet",
        help="Path to the input reviews file",
    )
    parser.add_argument(
        "--output-rid2iid",
        dest="path_output_rid2iid",
        default="data/amazon_books/rid2iid.pkl",
        help="Path to the output pickle file",
    )
    parser.add_argument(
        "--output-iid2rid",
        dest="path_output_iid2rid",
        default="data/amazon_books/iid2rid.pkl",
        help="Path to the output pickle file",
    )
    args = parser.parse_args()
    main(args)
