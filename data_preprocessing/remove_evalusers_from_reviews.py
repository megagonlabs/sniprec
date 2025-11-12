"""Remove users in the evaluation data from the reviews data."""

import argparse
import json

import pandas as pd


def main(args):
    # Load the reviews data
    df = pd.read_parquet(args.path_reviews)
    if "review_id" in df.columns:
        df.set_index("review_id", inplace=True)
    print(f"Loaded {len(df)} reviews from {args.path_reviews}")

    # Load the evaluation data
    user_ids = set()
    with open(args.path_evaldata, "r") as f:
        for line in f:
            record = json.loads(line)
            user_ids.add(record["user_id"])

    # Drop the reviews from the evaluation users
    df = df[~df["user_id"].isin(user_ids)]
    print(f"{len(df)} reviews left")

    # Save the output
    print(f"Saving the output to {args.path_output}")
    df.to_parquet(args.path_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r",
        "--reviews",
        dest="path_reviews",
        type=str,
        default="data/yelp_philadelphia/reviews.filtered-v1.parquet",
        help="Path to the reviews data",
    )
    parser.add_argument(
        "-e",
        "--evaldata",
        dest="path_evaldata",
        type=str,
        required=True,
        help="Path to the evaluation data",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=str,
        required=True,
        help="Path to save the output",
    )
    args = parser.parse_args()
    main(args)
