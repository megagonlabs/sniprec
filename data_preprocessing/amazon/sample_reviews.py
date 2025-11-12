"""Subsample Amazon Books data"""

from collections import defaultdict
from itertools import chain
from os import path
import argparse
import gzip
import hashlib
import json
import pickle

from tqdm import tqdm
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("-r", "--reviews", dest="path_reviews", default="data/amazon_books/raw/Books.verified.helpful.jsonl.gz", help="Helpful reviews (.jsonl.gz)")
parser.add_argument("-i", "--items", dest="path_items", default="data/amazon_books/raw/meta_Books.jsonl.gz", help="Items (.jsonl.gz)")
parser.add_argument("-n", "--num-items", type=int, default=10_000, help="Number of items to sample")
parser.add_argument("--main-category", type=str, help="Main category to include (Books, AMAZON FASHION, etc.)")
parser.add_argument("-c", "--category", type=str, nargs="*", default=[], help="Categories to include")
parser.add_argument("--seed", type=int, default=0, help="Random seed")
parser.add_argument("-o", "--output", dest="dir_output", default="data/amazon_books", help="Output directory")
args = parser.parse_args()

# Load items
item_data = defaultdict(list)
main_category = args.main_category
categories_to_include = set(args.category)
num_skipped_items = 0
print(f"Loading items from {args.path_items}")
if main_category is not None:
    print(f"Main category to include: {main_category}")
if len(categories_to_include) > 0:
    print(f"Categories to include: {categories_to_include}")
with gzip.open(args.path_items, "rt") as f:
    for line in tqdm(f, desc="Reading items"):
        item = json.loads(line)
        if main_category is not None and item["main_category"] != main_category:
            num_skipped_items += 1
            continue
        if len(categories_to_include) > 0 and len(categories_to_include.intersection(item["categories"])) == 0:
            num_skipped_items += 1
            continue
        item_data[item["parent_asin"]].append(item)
print(f"Loaded {len(item_data)} items ({num_skipped_items} skipped)")

# Load helpful reviews
reviews = {}  # review_id to review
iid2rids = defaultdict(list)  # item_id to review_ids
num_skipped_reviews = 0
print(f"Loading helpful reviews from {args.path_reviews}")
with gzip.open(args.path_reviews, "rt") as f:
    for line in tqdm(f, desc="Loading reviews"):
        review = json.loads(line)
        item_id = review["parent_asin"]
        if item_id not in item_data:
            num_skipped_reviews += 1
            continue
        review_id = str(review["parent_asin"]) + "@" + str(review["asin"]) + "@" + review["user_id"] + "@" + str(review["timestamp"])
        iid2rids[item_id].append(review_id)
        reviews[review_id] = review

print(f"Loaded {len(reviews)} on {len(iid2rids)} items ({num_skipped_reviews} skipped)")

# Filter out items with less than 10 reviews
n0 = len(iid2rids)
iid2rids = {iid: rids for iid, rids in iid2rids.items() if len(rids) >= 10}
print(f"Filtered out {n0 - len(iid2rids)} items with less than 10 reviews")

# Sample args.num_items items
print("Random seed:", args.seed)
rng = np.random.default_rng(args.seed)
iids = rng.choice(sorted(list(iid2rids.keys())), size=args.num_items, replace=False)
print(f"Sampled {len(iids)} items")
review_ids = list(chain.from_iterable(iid2rids[iid] for iid in iids))
n0 = len(review_ids)
review_ids = sorted(list(set(review_ids)))
print(f"Filtered out {n0 - len(review_ids)} duplicate reviews")

# Output

## Reviews
iid2rids_new = defaultdict(list)
rid2iid = {}
path_output_reviews = path.join(args.dir_output, "reviews.filtered-v1.jsonl.gz")
print(f"Writing {len(review_ids)} reviews to {path_output_reviews}")
with gzip.open(path_output_reviews, "wt") as f:
    for review_id in tqdm(review_ids, desc="Writing reviews"):
        review = reviews[review_id]
        # generate hash id for review id
        review["id"] = hashlib.shake_256(review_id.encode("utf_8")).hexdigest(8)
        review["item_id"] = review["parent_asin"]
        f.write(json.dumps(review) + "\n")

        iid2rids_new[review["parent_asin"]].append(review["id"])
        rid2iid[review["id"]] = review["parent_asin"]

path_iid2rids = path.join(args.dir_output, "iid2rids.v1.pkl")
print(f"Writing iid2rids to {path_iid2rids}")
with open(path_iid2rids, "wb") as f:
    pickle.dump(iid2rids_new, f)
path_rid2iid = path.join(args.dir_output, "rid2iid.v1.pkl")
print(f"Writing rid2iid to {path_rid2iid}")
with open(path_rid2iid, "wb") as f:
    pickle.dump(rid2iid, f)

## Items
path_output_items = path.join(args.dir_output, "items.filtered-v1.jsonl.gz")
print(f"Writing {len(iids)} items to {path_output_items}")
with gzip.open(path_output_items, "wt") as f:
    for iid in tqdm(sorted(iids), desc="Writing items"):
        assert len(item_data[iid]) == 1  # no duplicate items
        item = item_data[iid][0]
        item["item_id"] = iid
        f.write(json.dumps(item) + "\n")
