"""Conversation Simulation for Recommender System Evaluation.

This script simulates multi-turn conversations between user simulators and recommender systems
for evaluation purposes. Unlike the main experiment runners, this script focuses solely on
generating conversation data without performing recommendation evaluation.

The script:
1. Loads experiment configurations from YAML files
2. Simulates conversations between user simulators and recommenders
3. Logs detailed conversation histories with token usage
4. Outputs structured conversation data for later analysis

Usage:
    uv run python scripts/simulate_conversations.py config/experiments/path/to/config.yaml -o output.json -j 10

Example:
    uv run python scripts/simulate_conversations.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml -o output/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10
"""

from os import path
from pathlib import Path
from typing import Any
import argparse
import json
import sys
import time

from pathos.pools import ProcessPool
from tqdm import tqdm
from tqdm import trange
import copy
import yaml

sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))

from user_simulators.openai_simulator import OpenAIUserSimulator
from baselines.llm_recommender import LLMRecommender
from utils import set_random_seed


def run(kwargs: dict[str, Any]) -> None:
    """Run a batch of simulated conversations between a user simulator and recommender.

    This function executes multi-turn conversations for a given batch of simulation seeds,
    logging detailed conversation histories and token usage. Unlike the main experiment
    runners, this focuses solely on conversation generation without recommendation evaluation.

    Args:
        kwargs: Dictionary containing simulation parameters:
            - simulation_seeds (list[dict[str, Any]]): List of seed data (user reviews) for simulation.
            - experiment_config (dict[str, Any]): Experiment settings (e.g., turns, output paths, first question).
            - user_simulator_config (dict[str, Any]): Configuration for the user simulator LLM.
            - recommender_config (dict[str, Any]): Configuration for the recommender system.
            - path_output (Path): Base output path for conversation logs.
            - show_progressbar (bool, optional): Whether to display progress bars. Defaults to False.

    Returns:
        None. Results are written to JSONL files with conversation data.
    """
    # Extract parameters from kwargs
    simulation_seeds = kwargs["simulation_seeds"]
    experiment_config = kwargs["experiment_config"]
    user_simulator_config = kwargs["user_simulator_config"]
    recommender_config = kwargs["recommender_config"]
    base_path_output = kwargs["path_output"]
    show_progressbar = kwargs.get("show_progressbar", False)

    # Extract experiment configuration parameters
    exp_idx = experiment_config["idx"]  # Experiment batch index for parallel processing
    num_turns = experiment_config.get("num_turns", 5)  # Number of conversation turns

    # Set up progress tracking
    num_seeds = len(simulation_seeds)
    num_10pct = max(1, num_seeds // 10)  # Report progress every 10% completion
    iterator = simulation_seeds
    if show_progressbar:
        iterator = tqdm(iterator, desc="Running simulation")

    # Initialize the user simulator and recommender systems
    # This includes loading embeddings, models, and indices which can be time-consuming
    simulator = OpenAIUserSimulator(user_simulator_config)
    recommender = LLMRecommender(recommender_config)

    # Set up logging to track detailed conversation results
    # Each parallel job writes to a separate file with the job index suffix
    path_output = base_path_output.with_suffix(
        base_path_output.suffix + f"_{exp_idx}.jsonl"
    )
    f_output = open(path_output, "a")
    start_time = time.time()

    # Process each simulation seed (user review) to run a conversation
    for idx_session, simulation_seed in enumerate(iterator, start=1):
        # Initialize conversation session
        positive_item_id = simulation_seed[
            "item_id"
        ]  # Target item ID from the seed review
        simulator.start_new_session(
            simulation_seed
        )  # Load user context from review data
        recommender.start_new_session()  # Reset recommender state

        # Track conversation messages in API format for both participants
        messages = []  # List of {"role": "recommender"/"seeker", "content": "message"}

        # Set up turn iterator (with or without progress bar)
        inner_iterator = (
            trange(num_turns, desc="Simulation turns", leave=False)
            if show_progressbar
            else range(num_turns)
        )

        # Initialize session log structure
        log_session = {
            "review_id": simulation_seed["review_id"],
            "item_id": positive_item_id,
            "review": simulation_seed["review"]["text"],  # Original user review text
            "item_info": simulator.item_info_str,  # Item attributes/metadata
            "review_summary": simulator.item_review_summary_str,  # Summarized review content
            "turns": [],
        }

        # Execute multi-turn conversation
        for turn in inner_iterator:
            log_turn = {"turn": turn}

            if turn == 0:
                # First turn: System initiates with predefined question
                system_message = experiment_config["first_question"]
                messages.append(
                    {
                        "role": "recommender",
                        "content": system_message,
                    }
                )
                log_turn["system"] = system_message
                log_turn["system_input_tokens"] = (
                    0  # No API call for predefined message
                )
                log_turn["system_output_tokens"] = 0
            else:
                # Subsequent turns: Recommender generates response based on conversation history
                recommender_response = recommender.respond(messages)
                messages.append(
                    {"role": "recommender", "content": recommender_response["message"]}
                )
                log_turn["system"] = recommender_response["message"]
                log_turn["system_input_tokens"] = recommender_response.get(
                    "num_input_tokens", 0
                )
                log_turn["system_output_tokens"] = recommender_response.get(
                    "num_output_tokens", 0
                )

            # Get the user's response based on their review and conversation context
            user_response = simulator.respond(messages)
            messages.append({"role": "seeker", "content": user_response["message"]})
            log_turn["user"] = user_response["message"]
            log_turn["user_input_tokens"] = user_response.get("num_input_tokens", 0)
            log_turn["user_output_tokens"] = user_response.get("num_output_tokens", 0)

            # Save the completed turn to session log
            log_session["turns"].append(log_turn)

        # Write out the log
        f_output.write(json.dumps(log_session) + "\n")
        f_output.flush()

        # Report progress at every 10% completion with ETA
        if idx_session == 1 or idx_session % num_10pct == 0:
            elapsed_time = time.time() - start_time
            eta = elapsed_time / idx_session * (num_seeds - idx_session)
            print(
                f"[{exp_idx}] Session {idx_session}/{num_seeds} completed. ETA: {eta:.2f}s"
            )

    # Close the log file
    f_output.close()


def main(args: argparse.Namespace) -> None:
    """Main function to orchestrate conversation simulation experiments.

    This function loads configurations, sets up parallel processing if requested,
    runs conversation simulations, and merges results into a single output file.

    Args:
        args: Command line arguments containing:
            - path_exp_config: Path to experiment configuration YAML file
            - num_jobs: Number of parallel processes to use
            - num_seeds: Optional limit on number of seeds for testing
            - path_output: Output file path for conversation data

    Returns:
        None. Outputs conversation data to specified file path.
    """
    # Load the experiment configuration
    # Contains paths to data, number of turns, first question, and sub-config references
    with open(args.path_exp_config) as f:
        experiment_config = yaml.safe_load(f)

    # Load the simulation seeds (user reviews) for generating conversations
    # Each seed contains a user review and associated item information
    path_seeds = experiment_config["path_seeds"]
    with open(path_seeds, "r") as f:
        simulation_seeds = [json.loads(line) for line in f]
    print(f"Loaded {len(simulation_seeds)} simulation seeds from {path_seeds}")

    # Load the user simulator configuration
    # Contains LLM settings, prompts, and item information handling
    path_user_simulator_config = experiment_config["path_config"]["user_simulator"]
    print(f"Loading user simulator configuration from {path_user_simulator_config}")
    with open(path_user_simulator_config) as f:
        user_simulator_config = yaml.safe_load(f)

    # Load the recommender configuration
    # Contains LLM settings, retrieval indices, and conversation prompts
    path_recommender_config = experiment_config["path_config"]["recommender"]
    print(f"Loading recommender configuration from {path_recommender_config}")
    with open(path_recommender_config) as f:
        recommender_config = yaml.safe_load(f)
    # Set conversation-only mode to skip recommendation evaluation
    recommender_config["conversation_only"] = True

    # Execute conversation simulations
    print("Output file:", args.path_output)
    start_time = time.time()

    # Limit number of seeds for debugging/testing if specified
    if args.num_seeds is not None:
        simulation_seeds = simulation_seeds[: args.num_seeds]
        print(f"Limited to {args.num_seeds} seeds for testing")

    if args.num_jobs == 1:
        # Single-threaded execution
        experiment_config["idx"] = 0  # Single job index
        experiment_config["device_id"] = -1  # CPU-only (GPU support not implemented)
        kwargs = {
            "simulation_seeds": simulation_seeds,
            "experiment_config": experiment_config,
            "user_simulator_config": user_simulator_config,
            "recommender_config": recommender_config,
            "path_output": args.path_output,
            "show_progressbar": True,
        }
        run(kwargs)
    else:
        # Multi-threaded parallel execution
        print(f"Running {args.num_jobs} parallel jobs")

        # Split simulation seeds into balanced batches for parallel processing
        batch_size = len(simulation_seeds) // args.num_jobs
        if len(simulation_seeds) % args.num_jobs != 0:
            batch_size += 1  # Handle remainder by increasing batch size
        seed_batches = [
            simulation_seeds[i : i + batch_size]
            for i in range(0, len(simulation_seeds), batch_size)
        ]

        # Execute parallel jobs using ProcessPool
        with ProcessPool(args.num_jobs) as pool:
            tasks = []
            for idx, batch in enumerate(seed_batches):
                # Create independent copies of configs for each job to avoid conflicts
                _experiment_config = copy.deepcopy(experiment_config)
                _experiment_config["idx"] = idx  # Unique job identifier
                _experiment_config[
                    "device_id"
                ] = -1  # CPU-only (GPU support not implemented)
                tasks.append(
                    {
                        "simulation_seeds": copy.deepcopy(batch),
                        "experiment_config": _experiment_config,
                        "user_simulator_config": copy.deepcopy(user_simulator_config),
                        "recommender_config": copy.deepcopy(recommender_config),
                        "path_output": args.path_output,
                    }
                )
            # Execute all jobs in parallel
            pool.map(run, tasks)
    end_time = time.time()
    print(f"Simulation completed in {end_time - start_time:.2f} seconds")

    # Merge temporary JSONL files from parallel jobs into a single result
    path_output = args.path_output
    sessions = []
    for idx in range(args.num_jobs):
        # Read each temporary job-specific log file
        path_output_idx = path_output.with_suffix(path_output.suffix + f"_{idx}.jsonl")
        with open(path_output_idx, "r") as f_in:
            for line in f_in:
                sessions.append(json.loads(line.strip()))
        # Clean up temporary files
        path_output_idx.unlink()

    # Calculate and display token usage statistics across all conversations
    num_input_tokens = {"user": 0, "system": 0}
    num_output_tokens = {"user": 0, "system": 0}
    for session in sessions:
        for turn in session["turns"]:
            num_input_tokens["user"] += turn.get("user_input_tokens", 0)
            num_input_tokens["system"] += turn.get("system_input_tokens", 0)
            num_output_tokens["user"] += turn.get("user_output_tokens", 0)
            num_output_tokens["system"] += turn.get("system_output_tokens", 0)
    print(f"Total input tokens: {num_input_tokens}")
    print(f"Total output tokens: {num_output_tokens}")

    # Structure final output with sessions and comprehensive metadata
    output_data = {
        # Conversation sessions indexed by review ID for easy lookup
        "sessions": {session["review_id"]: session for session in sessions},
        # Metadata for reproducibility and analysis
        "metadata": {
            "path_seeds": str(path_seeds),
            "first_question": experiment_config["first_question"],
            "num_turns": experiment_config.get("num_turns", 5),
            "user_simulator_config": user_simulator_config,
            "recommender_llm_config": recommender_config["llm"],
            "num_jobs": args.num_jobs,
            "elapsed_time": end_time - start_time,
            "usage": {
                "num_input_tokens": num_input_tokens,
                "num_output_tokens": num_output_tokens,
                "num_sessions": len(sessions),
            },
        },
    }

    # Write final structured JSON output
    with open(path_output, "w") as f_out:
        json.dump(output_data, f_out, indent=2)

    print(f"Conversation data saved to {path_output}")
    print(f"Generated {len(sessions)} conversation sessions")


EPILOG = """
Examples:
    # Generate conversations for Yelp Philadelphia dataset with single process
    python scripts/simulate_conversations.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml -o output/yelp_philadelphia/conv.gpt-4o-mini.gpt-4o-mini.v1.json

    # Generate conversations with 10 parallel processes
    python scripts/simulate_conversations.py config/experiments/amazon_books/baseline/doc.gpt-4o-mini.v1.test.yaml -o output/test/amazon_books/conv.gpt-4o-mini.gpt-4o-mini.v1.json -j 10

    # Test with limited seeds for debugging
    python scripts/simulate_conversations.py config/experiments/amazon_clothing/baseline/doc.gpt-4o-mini.v1.test.yaml -o output/test/conv.json -n 10

Output Format:
    - JSON file with structured conversation data
    - Sessions indexed by review_id for easy lookup
    - Metadata including token usage and configuration details
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate conversational data for recommender system evaluation",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path_exp_config",
        type=Path,
        help="Path to the experiment configuration file (YAML). Must contain path_seeds, "
        "first_question, num_turns, and path_config with user_simulator and recommender configs.",
    )
    parser.add_argument(
        "-j",
        "--num-jobs",
        type=int,
        default=1,
        help="Number of parallel processes to use. Each process handles a batch of seeds independently.",
    )
    parser.add_argument(
        "-n",
        "--num-seeds",
        type=int,
        default=None,
        help="Limit number of seeds to process (useful for debugging and testing). "
        "If not specified, all seeds from path_seeds will be processed.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="path_output",
        type=Path,
        required=True,
        help="Path to the output JSON file. Will contain structured conversation data "
        "with sessions and metadata.",
    )
    args = parser.parse_args()

    # Set random seed for reproducible results across runs
    set_random_seed(0)

    main(args)
