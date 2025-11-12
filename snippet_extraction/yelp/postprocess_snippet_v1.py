"""Post-process snippets

(1) Filter out snippets extracted from reviews for validation/evaluation.
(2) Add snippets extracted from categories and attributes.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any
import ast
import argparse
import gzip
import json
import uuid

from tqdm import tqdm
import pandas as pd


def create_category_snippets(item_id: str, item: dict, categories: dict[str, Any]):
    """Create snippets from categories

    - categories: category (lowercase) -> {"sentence": str, "counts": int}"""
    item_categories = [c.strip().lower() for c in item["categories"].split(", ")]
    for c in item_categories:
        if c in categories:
            l = categories[c]["sentence"]
            p = {"Proposition": l}

            snippet_id = str(uuid.uuid4())
            snippet = {
                "id": snippet_id,
                "review_id": [],
                "user_id": [],
                "item_id": [item_id],
                "prop": p,
            }
            yield snippet


def create_attribute_snippets(item_id: str, item: dict, attributes: dict[str, Any]):
    """Create snippets from attributes

    - attributes: key (or key/subkey) -> value -> {"sentence": str, "counts": int}"""
    if "attributes" not in item or item["attributes"] is None:
        return
    assert isinstance(item["attributes"], dict)
    for key, value in item["attributes"].items():
        if value is not None and value.startswith("u'"):  # e.g. "u'no'"
            value = ast.literal_eval(value)
        value = value.strip("'")
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            for subkey, subvalue in ast.literal_eval(value).items():
                sent = attributes[f"{key}/{subkey}"][str(subvalue)]["sentence"]
                prop = {"Proposition": sent}

                snippet_id = str(uuid.uuid4())
                snippet = {
                    "id": snippet_id,
                    "review_id": [],
                    "user_id": [],
                    "item_id": [item_id],
                    "prop": prop,
                }
                yield snippet
            continue
        sent = attributes[key][value]["sentence"]
        prop = {"Proposition": sent}

        snippet_id = str(uuid.uuid4())
        snippet = {
            "id": snippet_id,
            "review_id": [],
            "user_id": [],
            "item_id": [item_id],
            "prop": prop,
        }
        yield snippet


def main(args):
    # Load the reviews
    df_review = pd.read_parquet(args.path_reviews)
    assert df_review.index.name == "review_id", (
        "Expected review_id to be the index of the DataFrame"
    )
    review_ids = set(df_review.index.unique())
    print(f"Loaded {len(review_ids)} unique reviews")

    # Load the Yelp categories
    with open(args.path_categories, "r") as f:
        categories = json.load(f)
    print(f"Loaded {len(categories)} categories")

    # Load the Yelp attributes
    with open(args.path_attributes, "r") as f:
        attributes = json.load(f)
    print(f"Loaded {len(attributes)} attributes")

    # Load the snippet
    snippets = {}  # snippet_id to snippet
    prop2ids = defaultdict(list)  # proposition sentence to snippet_ids
    counter_discarded = 0
    counter_empty = 0
    print(f"Load snippets from {args.path_snippets}")
    with gzip.open(args.path_snippets, "rt") as f:
        for line in tqdm(f):
            snippet = json.loads(line)

            rid = snippet["review_id"]
            assert isinstance(rid, str)
            if rid not in review_ids:  # snippets not from the training data
                counter_discarded += 1
                continue  # discard

            prop_text = snippet["prop"]["Proposition"].strip()
            if len(prop_text) == 0:  # no text
                counter_empty += 1
                continue

            snippet["prop"]["Proposition"] = prop_text
            snippet_id = snippet["id"]

            # Convert the data types of ID fields to list[str]
            for field in ["review_id", "user_id", "item_id"]:
                if isinstance(snippet[field], str):
                    snippet[field] = [snippet[field]]

            prop_signature = prop_text
            prop2ids[prop_signature].append(snippet_id)
            snippets[snippet_id] = snippet
    print(
        f"Number of snippets: {len(snippets)} (discarded {counter_discarded}, empty {counter_empty})"
    )
    print(f"Number of unique snippets: {len(prop2ids)}")

    # Create snippets from Yelp categories and attributes
    print(f"Load items from {args.path_items}")
    items = {}
    with gzip.open(args.path_items, "rt") as f:
        for line in f:
            item = json.loads(line)
            items[item["item_id"]] = item

    ## Categories
    for item_id, item in items.items():
        for snippet in create_category_snippets(item_id, item, categories=categories):
            prop_signature = snippet["prop"]["Proposition"]
            snippet_id = snippet["id"]
            prop2ids[prop_signature].append(snippet_id)
            snippets[snippet_id] = snippet
    print(f"After adding categories --> Number of unique snippets: {len(prop2ids)}")

    # Attributes
    for item_id, item in items.items():
        for snippet in create_attribute_snippets(item_id, item, attributes=attributes):
            prop_signature = snippet["prop"]["Proposition"]
            snippet_id = snippet["id"]
            prop2ids[prop_signature].append(snippet_id)
            snippets[snippet_id] = snippet
    print(f"After adding attributes --> Number of unique snippets: {len(prop2ids)}")

    # Merge the snippets
    for prop_signature, snippet_ids in tqdm(prop2ids.items(), desc="Merging snippets"):
        if len(snippet_ids) == 1:  # do not need to merge
            continue
        # Merge the snippets with the same prop_signature into the first one
        merged_snippet = snippets[snippet_ids[0]]

        # Collect the review_ids and item_ids
        review_ids = []
        syn_item_ids = []  # item IDs linked with synthetic snippets
        for snippet_id in snippet_ids:
            if len(snippets[snippet_id]["review_id"]) == 0:
                syn_item_ids += snippets[snippet_id]["item_id"]
                continue
            review_ids += snippets[snippet_id]["review_id"]
        for snippet_id in snippet_ids[1:]:
            del snippets[snippet_id]

        merged_snippet["review_id"] = sorted(list(set(review_ids)))
        # Add the corresponding user_id and item_id
        merged_snippet["user_id"] = []
        merged_snippet["item_id"] = []
        for review_id in merged_snippet["review_id"]:
            rev = df_review.loc[review_id]
            merged_snippet["user_id"].append(rev["user_id"])
            merged_snippet["item_id"].append(rev["item_id"])
        merged_snippet["review_id"] += ["" for _ in syn_item_ids]
        merged_snippet["user_id"] += ["" for _ in syn_item_ids]
        merged_snippet["item_id"] += syn_item_ids
        merged_snippet["user_id"] = sorted(list(set(merged_snippet["user_id"])))
        merged_snippet["item_id"] = sorted(list(set(merged_snippet["item_id"])))
        snippets[snippet_ids[0]] = merged_snippet

    print(f"Write {len(snippets)} snippets to {args.path_output}")
    with gzip.open(args.path_output, "wt") as f:
        for snippet in snippets.values():
            f.write(json.dumps(snippet) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-s",
        "--snippets",
        dest="path_snippets",
        type=Path,
        default="data/yelp_philadelphia/snippets.gpt-4o-mini.v1.jsonl.gz",
        help="Path to the Yelp snippets file (.jsonl.gz)",
    )
    parser.add_argument(
        "-r",
        "--reviews",
        dest="path_reviews",
        type=Path,
        default="data/yelp_philadelphia/split-v1/reviews.parquet",
        help="Path to the Yelp review data (.parquet) Index is review_id",
    )
    parser.add_argument(
        "--items",
        dest="path_items",
        type=Path,
        default="data/yelp_philadelphia/items.filtered-v1.jsonl.gz",
        help="Path to the Yelp items file (.jsonl.gz)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=Path,
        default="data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz",
        help="Path to the output file (.jsonl.gz)",
    )
    parser.add_argument(
        "-c",
        "--categories",
        dest="path_categories",
        type=Path,
        default="data/yelp_philadelphia/items.filtered-v1.categories-v1.gpt-4o-mini.json",
        help="Path to the Yelp categories file (.json)",
    )
    parser.add_argument(
        "-a",
        "--attributes",
        dest="path_attributes",
        type=Path,
        default="data/yelp_philadelphia/items.filtered-v1.attributes-v1.gpt-4o-mini.json",
        help="Path to the Yelp attributes file (.json)",
    )
    args = parser.parse_args()
    main(args)
