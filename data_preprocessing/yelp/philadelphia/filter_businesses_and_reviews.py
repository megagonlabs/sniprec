"""Extract good reviews that can be used for evaluation."""

import argparse
import gzip
import json

from tqdm import tqdm
import pandas as pd


def main(args):
    # Load the business data
    with open(args.path_businesses, "r") as f:
        businesses = [json.loads(line) for line in tqdm(f, desc="Reading businesses")]
    df_businesses = pd.DataFrame.from_records(businesses)
    df_businesses["item_id"] = df_businesses[
        "business_id"
    ]  # Add item_id for compatibility with other datasets
    df_businesses.set_index("item_id", inplace=True)
    n_businesses = len(df_businesses)
    print(f"Read {n_businesses} businesses from {args.path_businesses}")

    # Filter businesses by city
    if args.cities:
        indices = []
        for city_and_state in args.cities:
            city, state = city_and_state.lower().split("@")
            indices += df_businesses[
                (df_businesses["city"].apply(lambda t: t.lower()) == city)
                & (df_businesses["state"].apply(lambda t: t.lower()) == state)
            ].index.tolist()
        indices = sorted(list(set(indices)))
        df_businesses = df_businesses.loc[indices]
        print(f"Filtered to {len(df_businesses)} businesses in {args.cities}")

    # Drop businesses that do not have the "food" category
    invalid_business_ids = set()
    for business_id, business in df_businesses.iterrows():
        if not isinstance(business.get("categories"), str):
            # No valid categories
            invalid_business_ids.add(business_id)
            continue
        if "food" not in business["categories"].lower():
            invalid_business_ids.add(business_id)
            continue
    print(
        f"Dropping {len(invalid_business_ids)} businesses without the 'food' category"
    )
    df_businesses.drop(invalid_business_ids, axis=0, inplace=True)

    # Load the review data
    with open(args.path_reviews, "r") as f:
        reviews = [json.loads(line) for line in tqdm(f, desc="Reading reviews")]
    df_reviews = pd.DataFrame.from_records(reviews).set_index("review_id")
    df_reviews["id"] = df_reviews.index  # Add id for compatibility with other datasets
    df_reviews["item_id"] = df_reviews[
        "business_id"
    ]  # Add item_id for compatibility with other datasets
    print(f"Read {len(df_reviews)} reviews from {args.path_reviews}")
    n_reviews = len(df_reviews)

    # Find businesses with fewer than `min_reviews_per_business` reviews
    agg_business = df_reviews.groupby("item_id").size()
    invalid_business_ids = set(
        agg_business[agg_business < args.min_reviews_per_business].index
    )
    invalid_business_ids &= set(df_businesses.index)
    if len(invalid_business_ids) > 0:
        df_businesses.drop(invalid_business_ids, axis=0, inplace=True)

    # Drop reviews that are not for valid businesses
    valid_business_ids = set(df_businesses.index)
    df_reviews = df_reviews[df_reviews["item_id"].isin(valid_business_ids)]

    print(
        f"Removed {n_businesses - len(df_businesses)} businesses and {n_reviews - len(df_reviews)} reviews"
    )
    print(f"Final: {len(df_businesses)} businesses and {len(df_reviews)} reviews")
    print(f"Writing businesses to {args.path_item_out}")
    with gzip.open(args.path_item_out, "wt") as f:
        items = df_businesses.reset_index().to_dict(orient="records")
        f.write("\n".join([json.dumps(item) for item in items]))

    print(f"Writing reviews to {args.path_review_out}")
    with gzip.open(args.path_review_out, "wt") as f:
        reviews = df_reviews.reset_index().to_dict(orient="records")
        f.write("\n".join([json.dumps(review) for review in reviews]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r",
        "--reviews",
        dest="path_reviews",
        default="data/yelp/raw/yelp_academic_dataset_review.json",
        help="Path to the review file (.json)",
    )
    parser.add_argument(
        "-b",
        "--businesses",
        dest="path_businesses",
        default="data/yelp/raw/yelp_academic_dataset_business.json",
        help="Path to the business file",
    )
    parser.add_argument(
        "--cities",
        nargs="*",
        default=["Philadelphia@PA"],
        help="Cities to keep (city@state)",
    )
    parser.add_argument(
        "--min-reviews-per-business",
        dest="min_reviews_per_business",
        type=int,
        default=10,
        help="Minimum number of reviews per business",
    )
    parser.add_argument(
        "--review-out",
        dest="path_review_out",
        default="data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz",
        help="Output file for reviews (.jsonl.gz)",
    )
    parser.add_argument(
        "--item-out",
        dest="path_item_out",
        default="data/yelp_philadelphia/items.filtered-v1.jsonl.gz",
        help="Output file for businesses (.jsonl.gz)",
    )
    args = parser.parse_args()
    main(args)
