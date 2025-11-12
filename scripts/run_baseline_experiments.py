"""Baseline Recommender System Experiments Runner.

This script runs experiments using baseline recommender systems (document-based,
sentence-based, and snippet-based) to evaluate conversational recommendation performance.

The script:
1. Loads experiment configurations from YAML files
2. Runs simulated conversations between user simulators and recommenders
3. Evaluates recommendation quality using ranking metrics
4. Outputs detailed logs for analysis

Usage:
    uv run python run_baseline_experiments.py config/experiments/path/to/config.yaml -j 3

Example configs:
    - Document-based: config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml
    - Sentence-based: config/experiments/yelp_philadelphia/baseline/sent.gpt-4o-mini.v1.yaml
    - Snippet-based: config/experiments/yelp_philadelphia/baseline/snippet.gpt-4o-mini.v1.yaml
"""

from os import makedirs
from os import path
from pathlib import Path
from typing import Any, Union
import argparse
import json
import time

from pathos.pools import ProcessPool
from tqdm import tqdm
from tqdm import trange
import copy
import numpy as np
import sys
import yaml

sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))

from baselines.llm_recommender import ItemProfile
from baselines.llm_recommender import LLMRecommender
from user_simulators.openai_simulator import OpenAIUserSimulator
from utils import deep_equal_dict
from utils import set_random_seed


def calculate_rank(
    scored_items: dict[str, ItemProfile], positive_item_id: str, num_candidates: int
) -> dict[str, Union[bool, int]]:
    """Calculate ranking metrics for the positive item in the recommendation results.

    This function evaluates how well the recommender system performed by determining
    the position of the target (positive) item in the ranked list of recommendations.
    It handles tie-breaking scenarios and provides both optimistic and pessimistic
    position estimates.

    Args:
        scored_items: Dictionary mapping item IDs to ItemProfile objects with scores
        positive_item_id: ID of the target item that should be recommended
        num_candidates: Total number of candidate items in the dataset

    Returns:
        Dictionary containing ranking metrics:
            - answer_retrieved: Whether the positive item was found in scored results
            - answer_position_top: Best-case position (0-indexed, optimistic tie-breaking)
            - answer_position_bottom: Worst-case position (0-indexed, pessimistic tie-breaking)
            - answer_position: Random position within tied items range
    """
    result = {
        "answer_retrieved": False,
        "answer_position_top": -1,
        "answer_position_bottom": -1,
        "answer_position": -1,
    }

    # Sort items by score (descending) with tie-breaking favoring the positive item
    # This ensures consistent ranking behavior
    ranked_items = sorted(
        list(scored_items.values()),
        key=lambda x: (x.calc_weight(), x.id == positive_item_id),
        reverse=True,
    )
    ranked_item_ids = [item.id for item in ranked_items]
    ranked_item_scores = [item.calc_weight() for item in ranked_items]

    if positive_item_id in ranked_item_ids:
        # Positive item was retrieved - calculate its ranking position
        result["answer_retrieved"] = True
        result["answer_position_top"] = ranked_item_ids.index(positive_item_id)

        # Handle tied scores by calculating the range of possible positions
        answer_score = ranked_item_scores[result["answer_position_top"]]
        num_tied_items = ranked_item_scores.count(answer_score)
        result["answer_position_bottom"] = (
            result["answer_position_top"] + num_tied_items - 1
        )
    else:
        # Positive item not retrieved - assign worst possible positions
        result["answer_position_top"] = len(ranked_item_ids)
        result["answer_position_bottom"] = num_candidates
        num_tied_items = num_candidates - len(ranked_item_ids)

    # Assign a random position within the tied items range for final evaluation
    result["answer_position"] = result["answer_position_top"] + np.random.randint(
        num_tied_items
    )
    return result


def run(kwargs: dict[str, Any]) -> None:
    """Run a batch of simulated conversations between a user simulator and baseline recommender.

    This function executes multi-turn conversations for a given batch of simulation seeds,
    evaluating the recommender's performance in identifying user-preferred items. It supports
    both fresh conversations and precomputed ones for reproducibility, logs detailed metrics
    (e.g., ranking positions, token usage), and handles parallel processing.

    Args:
        kwargs: Dictionary containing experiment parameters.
            - simulation_seeds (list[dict[str, Any]]): List of seed data (user reviews) for simulation.
            - experiment_config (dict[str, Any]): Experiment settings (e.g., turns, output paths, precomputed conversations).
            - user_simulator_config (dict[str, Any]): Configuration for the user simulator LLM.
            - recommender_config (dict[str, Any]): Configuration for the baseline recommender system.
            - show_progressbar (bool, optional): Whether to display progress bars. Defaults to False.

    Returns:
        None. Results are written to log files in the experiment output directory.
    """
    simulation_seeds = kwargs["simulation_seeds"]
    experiment_config = kwargs["experiment_config"]
    user_simulator_config = kwargs["user_simulator_config"]
    recommender_config = kwargs["recommender_config"]
    show_progressbar = kwargs.get("show_progressbar", False)

    exp_idx = experiment_config["idx"]
    num_turns = experiment_config.get("num_turns", 5)

    # Load the pre-generated conversations if available
    path_conversations = experiment_config.get("path_conversations", None)
    precomputed_sessions = None
    if path_conversations is not None:
        with open(path_conversations, "r") as f:
            conv_data = json.load(f)
        print(f"[{exp_idx}] Loaded precomputed conversations from {path_conversations}")
        # Validation
        metadata = conv_data["metadata"]
        assert metadata["first_question"] == experiment_config["first_question"]
        assert metadata["num_turns"] == num_turns
        ## User simulator
        assert deep_equal_dict(metadata["user_simulator_config"], user_simulator_config)
        ## Recommender
        assert deep_equal_dict(
            metadata["recommender_llm_config"], recommender_config["llm"]
        )
        precomputed_sessions = conv_data["sessions"]

    num_seeds = len(simulation_seeds)
    num_10pct = max(1, num_seeds // 10)  # For progress reporting every 10%
    iterator = simulation_seeds
    if show_progressbar:
        iterator = tqdm(iterator, desc="Running simulation")

    # Initialize the user simulator and recommender systems
    # This includes loading embeddings, models, and indices which can be time-consuming
    simulator = OpenAIUserSimulator(user_simulator_config)
    recommender = LLMRecommender(recommender_config)

    # Get total number of candidate items for ranking evaluation
    num_candidates = recommender.get_num_candidates()

    # Set up logging to track detailed experiment results
    path_log = path.join(experiment_config["dir_output"], f"log_{exp_idx}.jsonl")
    f_log = open(path_log, "a")
    start_time = time.time()

    # Process each simulation seed (user review) to run a conversation
    for idx_session, simulation_seed in enumerate(iterator, start=1):
        # Extract the positive item ID that the user should prefer
        # Format differs between Yelp (business_id) and Amazon (item_id) datasets
        if "business_id" in simulation_seed:  # Yelp dataset
            positive_item_id = simulation_seed["business_id"]
        elif "item_id" in simulation_seed:  # Amazon dataset
            positive_item_id = simulation_seed["item_id"]
        else:
            raise ValueError("Unknown item ID format in simulation seed")
        # Initialize session for both simulator and recommender
        simulator.start_new_session(simulation_seed)
        recommender.start_new_session()

        # Track conversation messages in API format (role + content)
        messages = []
        inner_iterator = (
            trange(num_turns, desc="Simulation turns", leave=False)
            if show_progressbar
            else range(num_turns)
        )

        # Set up precomputed session handling for reproducible experiments
        precomputed_session = None
        retrieval_only = False  # Whether to skip LLM generation and only do retrieval
        if precomputed_sessions is not None:
            assert simulation_seed["review_id"] in precomputed_sessions, (
                f"Review ID {simulation_seed['review_id']} not found in precomputed sessions"
            )
            precomputed_session = precomputed_sessions[simulation_seed["review_id"]]
            retrieval_only = True  # Use precomputed responses but test retrieval

        # Track detailed logs for each conversation turn
        log_turns = []

        # Execute multi-turn conversation between user simulator and recommender
        for turn in inner_iterator:
            # Initialize log entry for this turn with base information
            log_turn = {
                "item_id": positive_item_id,
                "turn": turn,
                "review": simulation_seed["review"]["text"],
                "item_info": simulator.item_info_str,
                "review_summary": simulator.item_review_summary_str,
                "answer_position": -1,
                "answer_position_top": -1,
                "answer_position_bottom": -1,
            }

            if turn == 0:
                # First turn: system asks the opening question
                messages.append(
                    {
                        "role": "recommender",
                        "content": experiment_config["first_question"],
                    }
                )
                log_turn["system"] = experiment_config["first_question"]
                log_turn["system_input_tokens"] = (
                    0  # No LLM generation for first question
                )
                log_turn["system_output_tokens"] = 0
            else:
                # Subsequent turns: recommender generates response based on conversation
                # Use precomputed response if available (retrieval_only=True for testing)
                recommender_response = recommender.respond(
                    messages, retrieval_only=retrieval_only
                )
                if precomputed_session is not None:
                    # Override generated response with precomputed one for consistency
                    recommender_response["message"] = precomputed_session["turns"][
                        turn
                    ]["system"]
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
                # Evaluate the retrieved response
                ## Note: As this is based on the previous user response, it goes to the previous turn's log
                log_turns[-1].update(
                    calculate_rank(
                        recommender_response["scored_items"],
                        positive_item_id,
                        num_candidates=num_candidates,
                    )
                )
            # Get the user's message
            ## Use the precomputed user response if available
            if precomputed_session is not None:
                user_response = {"message": precomputed_session["turns"][turn]["user"]}
            else:
                user_response = simulator.respond(messages)
            messages.append({"role": "seeker", "content": user_response["message"]})
            log_turn["user"] = user_response["message"]
            log_turn["user_input_tokens"] = user_response.get("num_input_tokens", 0)
            log_turn["user_output_tokens"] = user_response.get("num_output_tokens", 0)

            # Save the log turn
            log_turns.append(log_turn)

        # Evaluate the final answer position
        recommender_response = recommender.respond(messages, retrieval_only=True)
        log_turns[-1]["extracted_intents"] = recommender_response.get(
            "extracted_intents", ""
        )
        log_turns[-1].update(
            calculate_rank(
                recommender_response["scored_items"],
                positive_item_id,
                num_candidates=num_candidates,
            )
        )

        # Write out the log
        f_log.write("\n".join(json.dumps(log_turn) for log_turn in log_turns) + "\n")

        # Report progress at every 10% completion with ETA
        if idx_session == 1 or idx_session % num_10pct == 0:
            elapsed_time = time.time() - start_time
            eta = elapsed_time / idx_session * (num_seeds - idx_session)
            print(
                f"[{exp_idx}] Session {idx_session}/{num_seeds} completed. ETA: {eta:.2f}s"
            )

    # Close the log file
    f_log.close()


def main(args) -> None:
    """Main entry point for baseline recommender experiments.

    1. Load and validate experiment configurations
    2. Load simulation seeds (user review data)
    3. Set up output directories with timestamps
    4. Execute experiments (single-threaded or parallel)
    5. Merge results into unified log files

    Args:
        args: Parsed command line arguments containing:
            - path_exp_config: Path to experiment YAML configuration
            - num_jobs: Number of parallel processes to use
            - num_seeds: Optional limit on number of seeds for testing

    Returns:
        None. Results are written to timestamped output directories.
    """
    # Load the main experiment configuration file
    # This contains paths to data, other configs, and experiment parameters
    with open(args.path_exp_config) as f:
        experiment_config = yaml.safe_load(f)

    # Load simulation seeds - these are user reviews that serve as evaluation data
    # Each seed contains user info, item info, and the user's review for simulation
    path_seeds = experiment_config["path_seeds"]
    with open(path_seeds, "r") as f:
        simulation_seeds = [json.loads(line) for line in f]
    print(f"Loaded {len(simulation_seeds)} simulation seeds from {path_seeds}")

    # Load user simulator configuration (LLM settings, prompts, item info sources)
    path_user_simulator_config = experiment_config["path_config"]["user_simulator"]
    print(f"Loading user simulator configuration from {path_user_simulator_config}")
    with open(path_user_simulator_config) as f:
        user_simulator_config = yaml.safe_load(f)

    # Load recommender system configuration (model, retrieval method, indices)
    path_recommender_config = experiment_config["path_config"]["recommender"]
    print(f"Loading recommender configuration from {path_recommender_config}")
    with open(path_recommender_config) as f:
        recommender_config = yaml.safe_load(f)

    # Create timestamped output directory to avoid overwriting results
    timestamp_str = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    output_prefix = ""
    if "label" in experiment_config:
        output_prefix = f"{experiment_config['label']}_"
    dir_output = path.join("output", f"{output_prefix}{timestamp_str}")
    makedirs(dir_output)
    experiment_config["dir_output"] = dir_output

    # Save the configuration files
    with open(path.join(dir_output, "exp_config.yaml"), "w") as f:
        yaml.safe_dump(experiment_config, f)
    with open(path.join(dir_output, "user_simulator_config.yaml"), "w") as f:
        yaml.safe_dump(user_simulator_config, f)
    with open(path.join(dir_output, "recommender_config.yaml"), "w") as f:
        yaml.safe_dump(recommender_config, f)

    # Run
    print("Output directory:", dir_output)
    if args.num_seeds is not None:
        simulation_seeds = simulation_seeds[: args.num_seeds]  # For debugging
    if args.num_jobs == 1:
        experiment_config["idx"] = 0
        experiment_config["device_id"] = -1  # TODO: implement GPU support
        kwargs = {
            "simulation_seeds": simulation_seeds,
            "experiment_config": experiment_config,
            "user_simulator_config": user_simulator_config,
            "recommender_config": recommender_config,
            "show_progressbar": True,
        }
        run(kwargs)
    else:
        print(f"Running {args.num_jobs} parallel jobs")
        # Split the seeds into args.num_jobs batches
        batch_size = len(simulation_seeds) // args.num_jobs
        if len(simulation_seeds) % args.num_jobs != 0:
            batch_size += 1
        seed_batches = [
            simulation_seeds[i : i + batch_size]
            for i in range(0, len(simulation_seeds), batch_size)
        ]
        with ProcessPool(args.num_jobs) as pool:
            tasks = []
            for idx, batch in enumerate(seed_batches):
                _experiment_config = copy.deepcopy(experiment_config)
                _experiment_config["idx"] = idx
                _experiment_config["device_id"] = -1  # TODO: implement GPU support
                tasks.append(
                    {
                        "simulation_seeds": copy.deepcopy(batch),
                        "experiment_config": _experiment_config,
                        "user_simulator_config": copy.deepcopy(user_simulator_config),
                        "recommender_config": copy.deepcopy(recommender_config),
                    }
                )
            pool.map(run, tasks)

    # Merge log_{idx}.jsonl into single log.jsonl
    path_log = path.join(dir_output, "log.jsonl")
    with open(path_log, "w") as f_out:
        for idx in range(args.num_jobs):
            path_log_idx = Path(path.join(dir_output, f"log_{idx}.jsonl"))
            with open(path_log_idx, "r") as f_in:
                for line in f_in:
                    f_out.write(line)
            # Remove the temporary log_{idx}.jsonl
            path_log_idx.unlink()


EPILOG = """
Examples:
    # Run document-based baseline with single process
    python run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/doc.gpt-4o-mini.v1.yaml

    # Run sentence-based baseline with 4 parallel processes
    python run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/sent.gpt-4o-mini.v1.yaml -j 4

    # Run snippet-based baseline with limited seeds for testing
    python run_baseline_experiments.py config/experiments/yelp_philadelphia/baseline/snippet.gpt-4o-mini.v1.yaml -n 10
"""
if __name__ == "__main__":
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(
        description="Run baseline recommender system experiments with simulated users",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )
    parser.add_argument(
        "path_exp_config",
        help="Path to the experiment configuration file (YAML). "
        "This file should specify paths to user simulator config, "
        "recommender config, and simulation seeds.",
    )
    parser.add_argument(
        "-j",
        "--num-jobs",
        type=int,
        default=1,
        help="Number of parallel processes to use. "
        "Each process handles a batch of simulation seeds.",
    )
    parser.add_argument(
        "-n",
        "--num-seeds",
        type=int,
        default=None,
        help="Limit the number of simulation seeds to process. "
        "Useful for debugging or quick testing. "
        "If not specified, all seeds from the config will be used.",
    )
    args = parser.parse_args()

    # Set deterministic random seed for reproducible results
    set_random_seed(0)

    main(args)
