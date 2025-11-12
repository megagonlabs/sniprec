"""Extract (user_id, item_id, review_id) triples for evaluation"""

from collections import defaultdict
from os import path
import argparse
import gzip
import json

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from tqdm import tqdm
import numpy as np
import pandas as pd


# Categories that are not food-related
IGNORE_CATEGORIESv1 = {
    "grocery",
    "delis",
    "public markets",
    "shopping",
    "meat shops",
    "farmers market" "candy stores",
    "convenience stores",
    "butcher",
    "music venues",
    "international grocery",
    "health markets",
    "herbs & spices",
    "kitchen supplies",
    "seafood markets",
    "distilleries",
    "organic stores",
    "caterers",
    "drugstores",
    "live/raw food",
    "bookstores",
    "food delivery services",
    "pharmacy",
    "department stores",
    "flowers & gifts",
    "candle stores",
    "hotels",
    "wine tasting classes",
    "csa",
    "karaoke",
    "pet adoption",
    "smokehouse",
    "venues & event spaces" "internet cafes",
    "food tours",
    "dance clubs",
    "pets",
    "florists",
    "nurseries & gardening",
    "brewing supplies",
    "discount store",
    "shopping centers",
    "event planning & services",
    "cooking schools",
    "skating rinks",
    "jazz & blues",
    "books",
    "festivals",
    "eatertainment",
    "arts & entertainment",
    "fashion",
    "catering",
    "cooking classes",
    "appliances",
    "wholesale stores",
    "hobby shops",
    "bike repair/maintenance",
    "beverage store",
    "tasting classes",
    "jewelry",
    "health & medical",
    "barre classes",
    "wedding planning",
    "home & garden",
    "print media",
    "gift shops",
    "saunas",
    "active life",
    "airlines",
    "cosmetics & beauty supply",
    "yoga",
    "hospitals",
    "walking tours",
    "comic books",
    "wine tasting room",
    "performing arts",
    "beer tours",
    "parks",
    "skin care",
    "music & video",
    "eyewear & opticians",
    "kitchen & bath",
    "banks & credit unions",
    "beauty & spas",
    "team building activities",
    "accessories",
    "videos & video game rental",
    "men's clothing",
    "herbal shops",
    "lan centers",
    "local services",
    "landmarks & historical buildings",
    "community service/non-profit",
    "life coach",
    "recycling center",
    "paint & sip",
    "financial advising",
}


def main(args):
    # Load the item data
    with gzip.open(args.path_item, "rt") as f:
        items = {}
        for line in f:
            item = json.loads(line)
            items[item["item_id"]] = item
    print(f"Read {len(items)} items from {args.path_item}")

    # Load the review data
    df_review = pd.read_parquet(args.path_review)
    if df_review["stars"].min() < 4:
        df_review = df_review[df_review["stars"] >= 4]
        print(f"Filtered reviews with stars < 4: {len(df_review)}")
    print(f"Read {len(df_review)} positive reviews from {args.path_review}")
    if df_review.index.name != "review_id":
        if df_review.index.name is not None:
            df_review.reset_index(inplace=True)
        df_review.set_index("review_id", inplace=True)

    # Count number of reviews per user
    user_review_counts = df_review["user_id"].value_counts()
    print(f"Number of users with reviews: {len(user_review_counts)}")
    df_review = df_review.merge(
        user_review_counts.rename("review_count"), left_on="user_id", right_index=True
    )

    # Filter reviews by length
    num_tokens = df_review["text"].apply(lambda x: len(x.split()))
    print(f"Number of tokens in the review: {num_tokens.describe()}")
    MIN_TOKENS = 100  # > ~60%
    MAX_TOKENS = 200  # < ~90%
    df_review = df_review[(num_tokens >= MIN_TOKENS) & (num_tokens <= MAX_TOKENS)]
    print(f"Filtered reviews with {MIN_TOKENS} to {MAX_TOKENS} tokens: {len(df_review)}")

    # Load the review category data
    invalid_review_ids = set()
    review_category = {}
    with open(args.path_review_category) as f:
        for line in f:
            record = json.loads(line)
            review_id = record["review_id"]
            category = record["category"]
            review_category[review_id] = category
            if category in IGNORE_CATEGORIESv1:
                invalid_review_ids.add(review_id)
    print(f"Found {len(invalid_review_ids)} reviews with invalid categories")
    df_review = df_review[~df_review.index.isin(invalid_review_ids)]
    print(f"---> {len(df_review)} reviews left after filtering")

    # Link users to items
    ## Create a bipartite graph
    item_indexer = defaultdict(lambda: len(item_indexer))
    user_indexer = defaultdict(lambda: len(user_indexer))
    from_indices, to_indices = [], []
    for user_id in tqdm(sorted(df_review["user_id"].unique()), desc="Indexing users"):
        user_idx = user_indexer[user_id]
        user_reviews = df_review[df_review["user_id"] == user_id]
        if isinstance(user_reviews, pd.Series):  # only one good review
            item_id = user_reviews["item_id"]
            item_idx = item_indexer[item_id]
            from_indices.append(user_idx)
            to_indices.append(item_idx)
        else:
            # Pick top-3 reviews
            top_reviews = user_reviews.reset_index().sort_values(
                ["stars", "useful", "review_count"], ascending=False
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
    print(f"Matched {sum(uidx2iidx >= 0)} users to items")

    # Retrieve reviews
    all_triples = []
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
            review_id = user_reviews.index
        else:
            review_id = user_reviews.reset_index().sort_values(
                ["stars", "useful", "review_id"], ascending=False
            ).iloc[0]["review_id"]
        all_triples.append((uid, iid, review_id))

    # Sample n_users users
    np.random.seed(0)
    np.random.shuffle(all_triples)
    triples = all_triples[: args.n_users]

    # Save
    print(f"Saving {len(triples)} triples to {args.path_output}/eval.jsonl")
    category_counts = defaultdict(int)
    with open(path.join(args.path_output, "eval.jsonl"), "w") as f:
        for uid, iid, rid in triples:
            example = {"review_id": rid, "user_id": uid, "item_id": iid}
            # Add the key category
            example["category"] = review_category[rid]
            category_counts[example["category"]] += 1
            # Add item information
            example["item"] = items[iid]
            # Add review information
            example["review"] = df_review.loc[rid].to_dict()
            f.write(json.dumps(example) + "\n")
    ## Show top-10 categories
    print("Top-10 categories:")
    for category, count in sorted(category_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"{category}: {count}")

    # Create a validation set (for quick evaluation, the size is args.n_users//2)
    ## Drop (user_id, item_id) pairs already used in the evaluation set
    df_review["uid@@@iid"] = df_review["user_id"] + "@@@" + df_review["item_id"]
    pairs_to_ignore = set([f"{uid}@@@{iid}" for uid, iid, _ in triples])
    df_review = df_review[~df_review["uid@@@iid"].isin(pairs_to_ignore)]
    df_review.drop("uid@@@iid", axis=1, inplace=True)
    ## Create a bipartite graph
    item_indexer = defaultdict(lambda: len(item_indexer))
    user_indexer = defaultdict(lambda: len(user_indexer))
    from_indices, to_indices = [], []
    for user_id in tqdm(sorted(df_review["user_id"].unique())):
        user_idx = user_indexer[user_id]
        user_reviews = df_review[df_review["user_id"] == user_id]
        if isinstance(user_reviews, pd.Series):  # only one good review
            item_id = user_reviews["item_id"]
            item_idx = item_indexer[item_id]
            from_indices.append(user_idx)
            to_indices.append(item_idx)
        else:
            # Pick top-3 reviews
            top_reviews = user_reviews.reset_index().sort_values(
                ["stars", "useful", "review_count"], ascending=False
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
    print(f"Matched {sum(uidx2iidx >= 0)} users to items for validation")

    # Retrieve reviews
    all_triples = []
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
            review_id = user_reviews.index
        else:
            review_id = user_reviews.reset_index().sort_values(
                ["stars", "useful", "review_id"], ascending=False
            ).iloc[0]["review_id"]
        all_triples.append((uid, iid, review_id))

    # Sample n_users users
    np.random.shuffle(all_triples)
    triples = all_triples[: args.n_users // 2]

    # Save
    print(f"Saving {len(triples)} triples to {args.path_output}/val.jsonl")
    category_counts = defaultdict(int)
    with open(path.join(args.path_output, "val.jsonl"), "w") as f:
        for uid, iid, rid in triples:
            example = {"review_id": rid, "user_id": uid, "item_id": iid}
            # Add the key category
            example["category"] = review_category[rid]
            category_counts[example["category"]] += 1
            # Add item information
            example["item"] = items[iid]
            # Add review information
            example["review"] = df_review.loc[rid].to_dict()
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
    parser.add_argument(
        "--review-category",
        dest="path_review_category",
        default="data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.category.gpt-4p1-mini.v1.jsonl",
        help="Path to the review category file",
    )
    args = parser.parse_args()
    main(args)
