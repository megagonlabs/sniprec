"""Extract "good" positive reviews from the review dataset.

Definition of a good review:
1. useful >= min_useful_votes (default: 1)
2. The reviewer has written at least min_reviews_per_user reviews and at most max_reviews_per_user reviews (default: 10 to 99)
"""

import argparse

import pandas as pd


def main(args):
    # Load the review data
    df_reviews = pd.read_parquet(args.path_reviews)
    if "review_id" in df_reviews.columns:
        if df_reviews.index.name == "id":
            df_reviews.reset_index(inplace=True)
        df_reviews = df_reviews.set_index("review_id")
    print(f"Read {len(df_reviews)} reviews from {args.path_reviews}")

    # Count the number of reviews per user
    agg_user = df_reviews.groupby("user_id").size()
    valid_user_ids = set(
        agg_user[
            (agg_user >= args.min_reviews_per_user)
            & (agg_user <= args.max_reviews_per_user)
        ].index
    )
    print(
        f"Found {len(valid_user_ids)} users with {args.min_reviews_per_user} to {args.max_reviews_per_user} reviews"
    )

    # Filter reviews by user ID
    df_reviews = df_reviews[df_reviews["user_id"].isin(valid_user_ids)]
    print(f"After filtering by user ID: {len(df_reviews)} reviews")

    # Filter reviews by useful votes
    df_reviews = df_reviews[df_reviews["useful"] >= args.min_useful_votes]
    print(f"After filtering by useful votes: {len(df_reviews)} reviews")

    # Filter reviews to keep only positive reviews (4-5 stars)
    df_reviews = df_reviews[df_reviews["stars"] >= 4]
    print(f"After filtering for positive reviews: {len(df_reviews)} reviews")

    # Save the filtered reviews
    print(f"Writing reviews to {args.path_output}")
    df_reviews.reset_index().to_parquet(args.path_output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r", "--reviews", dest="path_reviews",
        type=str,
        default="data/yelp_philadelphia/reviews.filtered-v1.parquet",
        help="Path to the review dataset",
    )
    parser.add_argument(
        "--min_useful_votes",
        type=int,
        default=1,
        help="Minimum number of useful votes",
    )
    parser.add_argument(
        "--min_reviews_per_user",
        type=int,
        default=10,
        help="Minimum number of reviews per user",
    )
    parser.add_argument(
        "--max_reviews_per_user",
        type=int,
        default=99,
        help="Maximum number of reviews per user",
    )
    parser.add_argument(
        "-o", "--output", dest="path_output",
        type=str,
        default="data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.parquet",
        help="Path to save the good reviews",
    )
    args = parser.parse_args()
    main(args)
