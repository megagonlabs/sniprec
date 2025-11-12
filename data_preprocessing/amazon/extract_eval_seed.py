"""Extract (user_id, item_id, review_id) triples for evaluation"""

from collections import defaultdict
from os import path
import argparse
import datetime
import gzip
import json

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from tqdm import tqdm
import numpy as np
import pandas as pd


def main(args):
    # Load the item data
    with gzip.open(args.path_item, "rt") as f:
        items = {}
        for line in f:
            item = json.loads(line)
            items[item["item_id"]] = item
    print(f"Read {len(items)} itemes from {args.path_item}")

    # Load the review data
    df_review_raw = pd.read_parquet(args.path_review)
    df_review = df_review_raw[df_review_raw["rating"] >= 4]
    print(f"Read {len(df_review)} positive reviews from {args.path_review}")

    # Check the distribution of tokens in the review
    num_tokens = df_review["text"].apply(lambda x: len(x.split()))
    print(f"Number of tokens in the review: {num_tokens.describe()}")
    MIN_TOKENS = 80  # ~ top 20%
    df_review = df_review[num_tokens >= MIN_TOKENS]
    print(f"Filtered reviews with shorter than {MIN_TOKENS} tokens: {len(df_review)}")

    # Load all review data and identify users with 10-99 reviews
    user_review_count = {user_id: 0 for user_id in df_review["user_id"].unique()}
    print(
        f"Counting reviews per user from {args.path_all_review} ({len(user_review_count)} users)"
    )
    with gzip.open(args.path_all_review, "rt") as f:
        for line in tqdm(f, desc="Counting reviews per user"):
            record = json.loads(line)
            user_id = record["user_id"]
            if user_id in user_review_count:
                user_review_count[user_id] += 1
    valid_users = set(
        [user_id for user_id, count in user_review_count.items() if 10 <= count < 100]
    )
    print(f"Found {len(valid_users)} users with 10-99 reviews")
    df_review = df_review[df_review["user_id"].isin(valid_users)]
    print(f"---> {len(df_review)} reviews left after filtering users")
    if "review_id" not in df_review.columns:
        df_review.reset_index(inplace=True)
    df_review.set_index("user_id", inplace=True)

    # Merge the item data into the review data (key: item_id)
    """df_review = df_review.merge(
        df_item,
        left_on="item_id",
        right_index=True,
        how="left",
        suffixes=("", "_item"),
    ) """

    # Link users to itemes
    item_indexer = defaultdict(lambda: len(item_indexer))
    user_indexer = defaultdict(lambda: len(user_indexer))
    from_indices, to_indices = [], []
    for user_id in tqdm(sorted(df_review.index.unique())):
        user_idx = user_indexer[user_id]
        user_reviews = df_review.loc[user_id]
        if isinstance(user_reviews, pd.Series):  # only one good review
            item_id = user_reviews["item_id"]
            item_idx = item_indexer[item_id]
            from_indices.append(user_idx)
            to_indices.append(item_idx)
        else:
            # Pick top-3 reviews
            top_reviews = user_reviews.sort_values(
                ["rating", "helpful_vote", "timestamp"], ascending=False
            ).iloc[:3]
            for _, review in top_reviews.iterrows():
                item_id = review["item_id"]
                item_idx = item_indexer[item_id]
                from_indices.append(user_idx)
                to_indices.append(item_idx)
    graph = coo_matrix(
        ([1] * len(from_indices), (from_indices, to_indices)),
        shape=(len(user_indexer), len(item_indexer)),
    )
    uids = [uid for uid, _ in sorted(user_indexer.items(), key=lambda x: x[1])]
    iids = [iid for iid, _ in sorted(item_indexer.items(), key=lambda x: x[1])]
    uidx2iidx = maximum_bipartite_matching(graph, perm_type="column")
    print(f"Matched {sum(uidx2iidx >= 0)} users to itemes")

    # Retrieve reviews
    all_triples = []
    df_review.reset_index(inplace=True)
    for uidx, iidx in enumerate(uidx2iidx):
        if iidx == -1:  # no match
            continue
        uid = uids[uidx]
        iid = iids[iidx]
        # Get review_id
        user_reviews = df_review[
            (df_review["user_id"] == uid) & (df_review["item_id"] == iid)
        ]
        if isinstance(user_reviews, pd.Series):
            review_id = user_reviews["review_id"]
        else:
            review_id = user_reviews.sort_values(
                ["rating", "helpful_vote", "review_id"], ascending=False
            ).iloc[0]["review_id"]
        all_triples.append((uid, iid, review_id))
    df_review.set_index("user_id", inplace=True)

    # Sample n_users users
    np.random.seed(0)
    np.random.shuffle(all_triples)
    triples = all_triples[: args.n_users]

    # Save
    print(f"Saving {len(triples)} triples to {args.path_output}/eval.jsonl")
    df_review_raw.reset_index(inplace=True)
    df_review_raw.set_index("review_id", inplace=True)
    category_counts = defaultdict(int)
    with open(path.join(args.path_output, "eval.jsonl"), "w") as f:
        for u, i, r in triples:
            example = {"review_id": r, "user_id": u, "item_id": i}
            # Add the key category
            example["category"] = items[i].get("categories", ["n/a"])
            if len(example["category"]) == 0:
                category_counts["n/a"] += 1
            else:
                category = " > ".join(example["category"])
                category_counts[category] += 1
            # Add item information
            example["item"] = items[i]
            # Add review information
            example["review"] = df_review_raw.loc[r].to_dict()
            timestamp = example["review"]["timestamp"] / 1000  # ms to s
            dt = datetime.datetime.fromtimestamp(timestamp, datetime.UTC)
            example["review"]["date"] = dt.isoformat()
            del example["review"]["images"]
            f.write(json.dumps(example) + "\n")

    ## Show top-10 categories
    print("Top-10 categories:")
    for category, count in sorted(category_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"{category}: {count}")

    # Create a validation set (for quick evaluation, the size is args.n_users//2)
    ## Drop (user_id, item_id) pairs already used in the evaluation set
    df_review["uid@@@iid"] = df_review.index + "@@@" + df_review["item_id"]
    pairs_to_ignore = set([f"{uid}@@@{iid}" for uid, iid, _ in triples])
    df_review = df_review[~df_review["uid@@@iid"].isin(pairs_to_ignore)]
    df_review.drop("uid@@@iid", axis=1, inplace=True)
    ## Create a bipartite graph
    item_indexer = defaultdict(lambda: len(item_indexer))
    user_indexer = defaultdict(lambda: len(user_indexer))
    from_indices, to_indices = [], []
    for user_id in tqdm(sorted(df_review.index.unique())):
        user_idx = user_indexer[user_id]
        user_reviews = df_review.loc[user_id]
        if isinstance(user_reviews, pd.Series):  # only one good review
            item_id = user_reviews["item_id"]
            item_idx = item_indexer[item_id]
            from_indices.append(user_idx)
            to_indices.append(item_idx)
        else:
            # Pick top-3 reviews
            top_reviews = user_reviews.sort_values(
                ["rating", "helpful_vote", "timestamp"], ascending=False
            ).iloc[:3]
            for _, review in top_reviews.iterrows():
                item_id = review["item_id"]
                item_idx = item_indexer[item_id]
                from_indices.append(user_idx)
                to_indices.append(item_idx)
    graph = coo_matrix(
        ([1] * len(from_indices), (from_indices, to_indices)),
        shape=(len(user_indexer), len(item_indexer)),
    )
    uids = [uid for uid, _ in sorted(user_indexer.items(), key=lambda x: x[1])]
    iids = [iid for iid, _ in sorted(item_indexer.items(), key=lambda x: x[1])]
    uidx2iidx = maximum_bipartite_matching(graph, perm_type="column")
    print(f"Matched {sum(uidx2iidx >= 0)} users to itemes for validation")

    # Retrieve reviews
    all_triples = []
    df_review.reset_index(inplace=True)
    for uidx, iidx in enumerate(uidx2iidx):
        if iidx == -1:  # no match
            continue
        uid = uids[uidx]
        iid = iids[iidx]
        # Get review_id
        user_reviews = df_review[
            (df_review["user_id"] == uid) & (df_review["item_id"] == iid)
        ]
        if isinstance(user_reviews, pd.Series):
            review_id = user_reviews["review_id"]
        else:
            review_id = user_reviews.sort_values(
                ["rating", "helpful_vote", "review_id"], ascending=False
            ).iloc[0]["review_id"]
        all_triples.append((uid, iid, review_id))
    df_review.set_index("review_id", inplace=True)

    # Sample n_users users
    np.random.shuffle(all_triples)
    triples = all_triples[: args.n_users // 2]

    # Save
    print(f"Saving {len(triples)} triples to {args.path_output}/val.jsonl")
    category_counts = defaultdict(int)
    with open(path.join(args.path_output, "val.jsonl"), "w") as f:
        for u, i, r in triples:
            example = {"review_id": r, "user_id": u, "item_id": i}

            # Add the key category
            example["category"] = items[i].get("categories", ["n/a"])
            if len(example["category"]) == 0:
                category_counts["n/a"] += 1
            else:
                category = " > ".join(example["category"])
                category_counts[category] += 1

            # Add item information
            example["item"] = items[i]

            # Add review information
            example["review"] = df_review_raw.loc[r].to_dict()
            timestamp = example["review"]["timestamp"] / 1000  # ms to s
            dt = datetime.datetime.fromtimestamp(timestamp, datetime.UTC)
            example["review"]["date"] = dt.isoformat()
            del example["review"]["images"]
            f.write(json.dumps(example) + "\n")
    ## Show top-10 categories
    print("Top-10 categories:")
    for category, count in sorted(category_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"{category}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-r",
        "--review",
        dest="path_review",
        default="data/amazon_books/reviews.filtered-v1.parquet",
        help="Path to the good review file (.parquet)",
    )
    parser.add_argument(
        "--all-review",
        dest="path_all_review",
        default="data/amazon_books/raw/Books.jsonl.gz",
        help="Path to the all review file (.jsonl.gz)",
    )
    parser.add_argument(
        "-i",
        "--item",
        dest="path_item",
        default="data/amazon_books/items.filtered-v1.jsonl.gz",
        help="Path to the good item file",
    )
    parser.add_argument(
        "-n",
        "--n-users",
        dest="n_users",
        type=int,
        default=1000,
        help="Number of seed users",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        default="data/amazon_books/split-v1",
        help="Output file",
    )
    args = parser.parse_args()
    main(args)
