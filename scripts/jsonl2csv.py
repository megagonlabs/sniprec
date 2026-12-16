"""Convert JSONL file to CSV file using Pandas"""

from pathlib import Path
import argparse
import json

import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", dest="path_input", type=Path, required=True, help="Path to the input JSONL file")
parser.add_argument("-o", "--output", dest="path_output", type=Path, help="Path to the output CSV file")
args = parser.parse_args()

# If the output path is not provided, use the input path with a different extension
if args.path_output is None:
    args.path_output = args.path_input.with_suffix(".csv")

# Load the JSONL file
print(f"Read data from {args.path_input}")
with open(args.path_input, "r") as f:
    data = [json.loads(line) for line in f]

# Convert to DataFrame
df = pd.DataFrame(data)

# Save to CSV
print(f"Save data to {args.path_output}")
df.to_csv(args.path_output, index=False)
