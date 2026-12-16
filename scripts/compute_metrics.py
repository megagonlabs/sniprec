"""Compute Hits@k, the average position, and MRR from the CSV output of jsonl2csv.py"""

from collections import defaultdict
import argparse

from scipy import stats
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", dest="path_input", type=str, help="Path to the input file")
parser.add_argument("--num-turns", type=int, default=5, help="Number of turns")
args = parser.parse_args()

df = pd.read_csv(args.path_input).set_index("item_id")
print(f"Read {len(df)} records from {args.path_input}")

NUM_TURNS = args.num_turns
for suffix in ["", "_top", "_bottom"]:
    if suffix == "":
        print("tie breaking = RANDOM")
    elif suffix == "_top":
        print("tie breaking = TOP")
    elif suffix == "_bottom":
        print("tie breaking = BOTTOM")
    answer_positions = defaultdict(list)  # turn -> list[position]
    for ans in df.index.unique():
        subset = df.loc[ans]
        found_correct_item = False
        for turn in range(NUM_TURNS):
            record = subset[subset["turn"] == turn]
            if len(record) == 0:
                answer_positions[turn].append(0)
                continue
            if found_correct_item:
                answer_positions[turn].append(0)
                continue
            pos = record[f"answer_position{suffix}"].values[0]
            answer_positions[turn].append(pos)
            if pos == 0:
                found_correct_item = True

    # Add 1 to the position
    for turn in range(NUM_TURNS):
        answer_positions[turn] = [pos + 1 for pos in answer_positions[turn]]
    ## The position should be a positive integer
    assert all([pos > 0 for pos in answer_positions[0]])

    # How many times does the system extract the intent?
    if "extracted_intents" in df.columns:
        print(f"Extracted intents: {df['extracted_intents'].notnull().sum()} / {len(df)}")
    print(f"Hit counts: {df['answer_retrieved'].sum()}/{len(df)}")

    # Print the hits@1, 5, 10 for each turn
    data = {"turn": []}
    for k in [1, 5, 10]:
        data[f"hits@{k}"] = []
    data["avg_pos"] = []
    data["avg_mrr"] = []
    for k in [1, 5, 10]:
        data[f"hits@{k}_95ci"] = []
    data["avg_pos_95ci"] = []
    data["avg_mrr_95ci"] = []
    N = len(df.index.unique())
    
    def calculate_mean_and_ci(data):
        """Calculate the mean and 95% CI of the data"""
        mean = np.mean(data)
        std_err = stats.sem(data)  # Compute standard error of the mean
        ci = stats.t.interval(0.95, len(data) - 1, loc=mean, scale=std_err)
        return mean, ci

    for turn in range(NUM_TURNS):
        data["turn"].append(turn)
        hits_1 = [pos == 1 for pos in answer_positions[turn]]
        hits_5 = [1 <= pos <= 5 for pos in answer_positions[turn]]
        hits_10 = [1 <= pos <= 10 for pos in answer_positions[turn]]
        positions = answer_positions[turn]
        mrr = [1 / pos for pos in positions]
        for label, values in zip(["hits@1", "hits@5", "hits@10", "avg_pos", "avg_mrr"], [hits_1, hits_5, hits_10, positions, mrr]):
            mean, ci = calculate_mean_and_ci(values)
            data[label].append(mean)
            data[f"{label}_95ci"].append(f"{ci[0]:.2f}-{ci[1]:.2f}")

    metrics = pd.DataFrame.from_dict(data).set_index("turn")
    print(metrics.to_markdown())
    print()
    
    # Print the table in the csv format
    print(metrics.to_csv())
    print()
    print()
