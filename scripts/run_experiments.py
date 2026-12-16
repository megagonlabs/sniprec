"""SnipRec Experiments Runner.

This script runs experiments using the SnipRec recommender system to evaluate
conversational recommendation performance. The system simulates conversations
between user simulators and the recommender to assess recommendation quality.

The script supports:
1. GPU-accelerated inference for faster processing
2. Parallel execution across multiple processes/GPUs
3. Pre-generated conversation replay for consistent evaluation
4. Comprehensive logging and metrics collection

Usage:
    # Single GPU experiment
    CUDA_VISIBLE_DEVICES=0 uv run python run_experiments.py config.yaml --use-gpu

    # Multi-GPU parallel experiment
    CUDA_VISIBLE_DEVICES=0,1,2 uv run python run_experiments.py config.yaml -j 3 --use-gpu

    # CPU-only experiment with limited samples for testing
    uv run python run_experiments.py config.yaml -n 10

Example configs:
    - config/experiments/yelp_philadelphia/sniprec/model-ask.gpt-4o-mini.v2.test.yaml
    - config/experiments/amazon_books/sniprec/model-ask.gpt-4o-mini.v3.test.yaml
"""

from os import makedirs
from os import path
from pathlib import Path
from typing import Any
import argparse
import json
import logging
import sys
import time

from pathos.pools import ProcessPool

from tqdm import tqdm
from tqdm import trange
import copy
import numpy as np
import torch
import yaml

sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))

from recommenders.llm_sniprec import ItemProfile
from recommenders.llm_sniprec import LLMSnipRec
from user_simulators.openai_simulator import OpenAIUserSimulator
from utils import deep_equal_dict
from utils import set_random_seed


def calculate_rank(
    scored_items: dict[str, ItemProfile], positive_item_id: str, num_candidates: int
) -> dict[str, bool | int]:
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
    # This ensures consistent ranking behavior across runs
    ranked_item = sorted(
        list(scored_items.values()),
        key=lambda x: (x.calc_weight(), x.id == positive_item_id),
        reverse=True,
    )
    ranked_item_ids = [item.id for item in ranked_item]
    ranked_item_scores = [item.calc_weight() for item in ranked_item]

    if positive_item_id in ranked_item_ids:
        # The positive item was found in the ranked results
        result["answer_retrieved"] = True
        result["answer_position_top"] = ranked_item_ids.index(positive_item_id)

        # Calculate number of tied items with the same score
        answer_score = ranked_item_scores[result["answer_position_top"]]
        num_tied_items = ranked_item_scores.count(answer_score)
        result["answer_position_bottom"] = (
            result["answer_position_top"] + num_tied_items - 1
        )
    else:
        # The positive item was not found in the scored results
        result["answer_position_top"] = len(ranked_item_ids)
        result["answer_position_bottom"] = num_candidates
        num_tied_items = num_candidates - len(ranked_item_ids)

    # Assign a random position within the tied items range for final evaluation
    result["answer_position"] = result["answer_position_top"] + np.random.randint(
        num_tied_items
    )
    return result


def run(kwargs: dict[str, Any]) -> None:
    """Run a single experiment session with multiple conversation simulations.

    This function executes the core experiment logic by:
    1. Loading and validating configurations
    2. Setting up user simulator and recommender systems
    3. Running conversations for each simulation seed
    4. Evaluating recommendation performance using ranking metrics
    5. Logging detailed results and timing information

    Args:
        kwargs: Dictionary containing experiment parameters:
            - simulation_seeds: List of user review seeds for simulation
            - experiment_config: Experiment configuration (paths, settings, etc.)
            - user_simulator_config: User simulator configuration
            - recommender_config: Recommender system configuration
            - show_progressbar: Whether to display progress bars (default: False)

    The function writes results to JSONL log files in the output directory specified
    in experiment_config["dir_output"]. Each log entry contains conversation turns,
    ranking metrics, token usage, and timing information.
    """
    # Suppress verbose logging from transformer libraries
    logging.getLogger("sentence-transformers").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.ERROR)

    # Extract experiment parameters
    simulation_seeds = kwargs["simulation_seeds"]
    experiment_config = kwargs["experiment_config"]
    user_simulator_config = kwargs["user_simulator_config"]
    recommender_config = kwargs["recommender_config"]
    show_progressbar = kwargs.get("show_progressbar", False)

    exp_idx = experiment_config["idx"]
    num_turns = experiment_config.get("num_turns", 5)

    # Load pre-generated conversations if available for reproducible evaluation
    path_conversations = experiment_config.get("path_conversations", None)
    precomputed_sessions = None
    if path_conversations is not None:
        with open(path_conversations, "r") as f:
            conv_data = json.load(f)
        print(f"[{exp_idx}] Loaded precomputed conversations from {path_conversations}")

        # Validate that pre-generated conversations match current configuration
        metadata = conv_data["metadata"]
        assert metadata["first_question"] == experiment_config["first_question"]
        assert metadata["num_turns"] == num_turns

        # Validate user simulator configuration consistency
        assert deep_equal_dict(
            metadata["user_simulator_config"], user_simulator_config
        )
        # Validate recommender configuration consistency
        assert deep_equal_dict(
            metadata["recommender_llm_config"], recommender_config["llm"]
        )
        precomputed_sessions = conv_data["sessions"]

    # Configure device assignment for GPU support
    device_id = experiment_config.get("device_id", -1)
    user_simulator_config["device_id"] = device_id
    recommender_config["device_id"] = device_id

    # Setup progress tracking
    num_seeds = len(simulation_seeds)
    num_10pct = max(1, num_seeds // 10)  # For progress reporting every 10%
    iterator = simulation_seeds
    if show_progressbar:
        iterator = tqdm(iterator, desc="Running simulation")
    print(f"[{exp_idx}] Running simulation with {num_seeds} seeds")

    # Initialize user simulator and recommender (loads embeddings, models, etc.)
    simulator = OpenAIUserSimulator(user_simulator_config)
    recommender = LLMSnipRec(recommender_config)

    num_candidates = recommender.get_num_candidates()

    # Setup logging infrastructure
    path_log = path.join(experiment_config["dir_output"], f"log_{exp_idx}.jsonl")
    f_log = open(path_log, "a")
    start_time = time.time()

    # Track running times for performance analysis
    running_times = {
        module: []
        for module in [
            "parser",           # Intent parsing from user responses
            "parser/api",       # API calls within parser
            "expander",         # Query expansion operations
            "expander/api",     # API calls within expander
            "retriever",        # Snippet retrieval from FAISS index
            "validator",        # NLI-based snippet validation
            "scorer",           # Item scoring and ranking
            "responder",        # LLM response generation
            "responder/api",    # API calls within responder
        ]
    }
    # Main simulation loop: process each user seed to simulate conversations
    for idx_session, simulation_seed in enumerate(iterator, start=1):
        # Extract target item ID based on dataset format
        if "business_id" in simulation_seed:  # Yelp dataset
            positive_item_id = simulation_seed["business_id"]
        elif "item_id" in simulation_seed:     # Amazon datasets
            positive_item_id = simulation_seed["item_id"]
        else:
            raise ValueError("Unknown item ID field in simulation seed")

        # Initialize session state
        simulator.start_new_session(simulation_seed)
        recommender.start_new_session()
        messages = []  # Conversation history in OpenAI API format

        # Setup progress tracking for conversation turns
        inner_iterator = (
            trange(num_turns, desc="Simulation turns", leave=False)
            if show_progressbar
            else range(num_turns)
        )

        # Load precomputed session if available for reproducible evaluation
        precomputed_session = None
        retrieval_only = False
        if precomputed_sessions is not None:
            assert simulation_seed["review_id"] in precomputed_sessions, (
                f"Review ID {simulation_seed['review_id']} not found in precomputed sessions"
            )
            precomputed_session = precomputed_sessions[simulation_seed["review_id"]]
            retrieval_only = True  # Only evaluate retrieval, don't generate new responses

        log_turns = []  # Store log data for each conversation turn
        # Conversation loop: simulate multi-turn conversation
        for turn in inner_iterator:
            # Initialize log entry for this turn
            log_turn = {
                "item_id": positive_item_id,
                "turn": turn,
                "review": simulation_seed["review"]["text"],
                "item_info": simulator.item_info_str,
                "review_summary": simulator.item_review_summary_str,
                "answer_position": -1,
                "answer_position_top": -1,
                "answer_position_bottom": -1,
                "answer_retrieved": False,
                "extracted_intents": "",
            }

            if turn == 0:
                # First turn: system provides initial question
                messages.append(
                    {
                        "role": "recommender",
                        "content": experiment_config["first_question"],
                    }
                )
                log_turn["system"] = experiment_config["first_question"]
                log_turn["system_input_tokens"] = 0
                log_turn["system_output_tokens"] = 0
            else:
                # Subsequent turns: recommender generates follow-up questions
                recommender_response = recommender.respond(messages, retrieval_only=retrieval_only)

                # Use precomputed response if available, otherwise use generated response
                if precomputed_session is not None:
                    recommender_response["message"] = precomputed_session["turns"][turn]["system"]

                messages.append(
                    {"role": "recommender", "content": recommender_response["message"]}
                )

                # Log recommender turn information
                log_turns[-1]["extracted_intents"] = recommender_response.get(
                    "extracted_intents", ""
                )
                log_turn["system"] = recommender_response["message"]
                log_turn["system_input_tokens"] = recommender_response.get(
                    "num_input_tokens", 0
                )
                log_turn["system_output_tokens"] = recommender_response.get(
                    "num_output_tokens", 0
                )
                log_turn["snippet_summary"] = recommender_response.get(
                    "snippet_summary", ""
                )

                # Track running times for performance analysis
                for module, running_time in recommender_response.get(
                    "running_times", {}
                ).items():
                    running_times[module].append(running_time)

                # Evaluate recommendation performance based on previous user response
                # Note: This evaluation is based on the previous turn's user input
                log_turns[-1].update(
                    calculate_rank(
                        recommender_response["scored_items"],
                        positive_item_id,
                        num_candidates=num_candidates,
                    )
                )

            # Get user response
            if precomputed_session is not None:
                # Use precomputed user response for reproducible evaluation
                user_response = {"message": precomputed_session["turns"][turn]["user"]}
            else:
                # Generate new user response using simulator
                user_response = simulator.respond(messages)

            messages.append({"role": "seeker", "content": user_response["message"]})

            # Log user turn information
            log_turn["user"] = user_response["message"]
            log_turn["user_input_tokens"] = user_response.get("num_input_tokens", 0)
            log_turn["user_output_tokens"] = user_response.get("num_output_tokens", 0)

            # Store the completed turn log
            log_turns.append(log_turn)

        # Final evaluation: assess recommendation quality after complete conversation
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

        # Write conversation results to log file
        f_log.write("\n".join(json.dumps(log_turn) for log_turn in log_turns) + "\n")

        # Progress reporting: display ETA every 10% completion
        if idx_session == 1 or idx_session % num_10pct == 0:
            elapsed_time = time.time() - start_time
            eta = elapsed_time / idx_session * (num_seeds - idx_session)
            print(
                f"[{exp_idx}] Session {idx_session}/{num_seeds} completed. ETA: {eta:.2f}s"
            )

    # Cleanup and final reporting
    f_log.close()

    # Report API token usage for cost tracking
    print("Token usage:")
    print(f"User simulator: {simulator.openai_usage}")
    print(f"Recommender: {recommender.openai_usage}")

    # Report performance timing statistics (N, avg, std, min, max)
    print("Running times:")
    for module, times in running_times.items():
        if times:
            times = np.array(times)
            print(
                f"{module}: {len(times)}, {times.mean():.10f}, {times.std():.10f}, {times.min():.10f}, {times.max():.10f}"
            )
        else:
            print(f"{module}: 0, 0, 0, 0, 0")


def main(args) -> None:
    """Main entry point for running SnipRec experiments.

    This function orchestrates the complete experiment pipeline:
    1. Loads experiment, user simulator, and recommender configurations
    2. Sets up output directories and saves configuration files
    3. Handles single-process or multi-process execution
    4. Merges results from parallel jobs into unified log files

    Args:
        args: Command line arguments containing:
            - path_exp_config: Path to YAML experiment configuration
            - num_jobs: Number of parallel processes to run
            - num_seeds: Optional limit on number of seeds (for testing)
            - use_gpu: Whether to enable GPU acceleration
    """
    # Load experiment configuration from YAML file
    with open(args.path_exp_config) as f:
        experiment_config = yaml.safe_load(f)

    # Load simulation seeds (user reviews for user simulator)
    path_seeds = experiment_config["path_seeds"]
    with open(path_seeds, "r") as f:
        simulation_seeds = [json.loads(line) for line in f]
    print(f"Loaded {len(simulation_seeds)} simulation seeds from {path_seeds}")

    # Load user simulator configuration
    path_user_simulator_config = experiment_config["path_config"]["user_simulator"]
    print(f"Loading user simulator configuration from {path_user_simulator_config}")
    with open(path_user_simulator_config) as f:
        user_simulator_config = yaml.safe_load(f)

    # Load recommender configuration
    path_recommender_config = experiment_config["path_config"]["recommender"]
    print(f"Loading recommender configuration from {path_recommender_config}")
    with open(path_recommender_config) as f:
        recommender_config = yaml.safe_load(f)

    # Setup output directory with timestamp
    timestamp_str = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    output_prefix = ""
    if "label" in experiment_config:
        output_prefix = f"{experiment_config['label']}_"
    dir_output = path.join("output", f"{output_prefix}{timestamp_str}")
    makedirs(dir_output)
    experiment_config["dir_output"] = dir_output

    # Save configuration files for reproducibility
    with open(path.join(dir_output, "exp_config.yaml"), "w") as f:
        yaml.safe_dump(experiment_config, f)
    with open(path.join(dir_output, "user_simulator_config.yaml"), "w") as f:
        yaml.safe_dump(user_simulator_config, f)
    with open(path.join(dir_output, "recommender_config.yaml"), "w") as f:
        yaml.safe_dump(recommender_config, f)

    print("Output directory:", dir_output)

    # Limit seeds for debugging/testing if specified
    if args.num_seeds is not None:
        simulation_seeds = simulation_seeds[: args.num_seeds]

    if args.num_jobs == 1:
        # Single-process execution
        experiment_config["idx"] = 0
        experiment_config["device_id"] = -1  # CPU by default
        if args.use_gpu and torch.cuda.is_available():
            experiment_config["device_id"] = 0

        kwargs = {
            "simulation_seeds": simulation_seeds,
            "experiment_config": experiment_config,
            "user_simulator_config": user_simulator_config,
            "recommender_config": recommender_config,
            "show_progressbar": True,
        }
        run(kwargs)
    else:
        # Multi-process parallel execution
        print(f"Running {args.num_jobs} parallel jobs")

        # Split simulation seeds into batches for parallel processing
        batch_size = len(simulation_seeds) // args.num_jobs
        if len(simulation_seeds) % args.num_jobs != 0:
            batch_size += 1
        seed_batches = [
            simulation_seeds[i : i + batch_size]
            for i in range(0, len(simulation_seeds), batch_size)
        ]

        # Setup GPU support if requested
        if args.use_gpu and torch.cuda.is_available():
            # Verify sufficient GPUs are available
            assert torch.cuda.device_count() >= args.num_jobs, "Insufficient GPUs"
            # Set multiprocessing start method for GPU compatibility
            import multiprocessing
            multiprocessing.set_start_method("spawn", force=True)

        # Execute parallel jobs
        with ProcessPool(args.num_jobs) as pool:
            tasks = []
            for idx, batch in enumerate(seed_batches):
                _experiment_config = copy.deepcopy(experiment_config)
                _experiment_config["idx"] = idx
                _experiment_config["device_id"] = -1
                if args.use_gpu and torch.cuda.is_available():
                    _experiment_config["device_id"] = idx
                tasks.append(
                    {
                        "simulation_seeds": batch,
                        "experiment_config": _experiment_config,
                        "user_simulator_config": user_simulator_config,
                        "recommender_config": recommender_config,
                    }
                )
            pool.map(run, tasks)

    # Merge parallel job logs into single unified log file
    path_log = path.join(dir_output, "log.jsonl")
    with open(path_log, "w") as f_out:
        for idx in range(args.num_jobs):
            path_log_idx = Path(path.join(dir_output, f"log_{idx}.jsonl"))
            with open(path_log_idx, "r") as f_in:
                for line in f_in:
                    f_out.write(line)
            # Clean up temporary per-job log files
            path_log_idx.unlink()

EPILOG = """
Examples:
    # Single GPU experiment with default settings
    CUDA_VISIBLE_DEVICES=0 uv run python run_experiments.py config.yaml --use-gpu

    # Multi-GPU parallel experiment (requires 3 GPUs)
    CUDA_VISIBLE_DEVICES=0,1,2 uv run python run_experiments.py config.yaml -j 3 --use-gpu

    # CPU-only experiment with limited seeds for testing
    uv run python run_experiments.py config.yaml -n 10

    # Full validation run with 3 parallel CPU processes
    uv run python run_experiments.py config.yaml -j 3
""".strip()
if __name__ == "__main__":
    # Setup command line argument parser
    parser = argparse.ArgumentParser(
        description="Run SnipRec recommendation system experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG
    )
    parser.add_argument(
        "path_exp_config",
        help="Path to the experiment configuration file (YAML format)"
    )
    parser.add_argument(
        "-j", "--num-jobs",
        type=int,
        default=1,
        help="Number of parallel jobs/processes to run (default: 1)"
    )
    parser.add_argument(
        "-n", "--num-seeds",
        type=int,
        default=None,
        help="Limit number of simulation seeds for testing (default: use all seeds)"
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Enable GPU acceleration for inference (requires CUDA)"
    )

    args = parser.parse_args()

    # Set random seed for reproducible results
    set_random_seed(0)

    # Run the experiment
    main(args)
