"""Utility Functions

Example Usage:
    ```python
    from utils import call_openai_api, set_random_seed

    # Set reproducible random state
    set_random_seed(42)

    # Make API call with automatic rate limiting
    response = call_openai_api(
        messages=[{"role": "user", "content": "Hello"}],
        model_name="gpt-4o-mini-2024-07-18"
    )
    ```
"""

import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel
import instructor
import numpy as np
import openai
import torch

# Configure logging for this module
logger = logging.getLogger(__name__)

# ============================================================================
# LLM API CLIENT SETUP
# ============================================================================

# Load environment variables from .env file (override existing values)
load_dotenv(override=True)

# OpenAI API Configuration
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    logger.warning("OPENAI_API_KEY not found in environment variables")

# Initialize OpenAI clients for both regular and structured output generation
openai_client = openai.OpenAI(api_key=openai_api_key)
openai_client_instructor = instructor.from_openai(openai_client)

# Note: The current version of the OpenAI API supports StructuredOutput natively,
# so Instructor is mainly used for backwards compatibility and Fireworks integration

# Fireworks AI API Configuration (optional)
# Fireworks provides access to models like Llama
fireworks_client: Optional[openai.OpenAI] = None
fireworks_client_instructor: Optional[instructor.Instructor] = None

if "FIREWORKS_API_KEY" in os.environ:
    fireworks_client = openai.OpenAI(
        base_url="https://api.fireworks.ai/inference/v1",
        api_key=os.getenv("FIREWORKS_API_KEY"),
    )
    fireworks_client_instructor = instructor.from_openai(fireworks_client)
    logger.info("Fireworks API client initialized")
else:
    logger.info("FIREWORKS_API_KEY not found - Fireworks models will not be available")


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def set_random_seed(seed: int = 0) -> None:
    """Set reproducible random seeds across all relevant libraries.

    This function ensures reproducible results across experiments by setting
    random seeds for Python's random module, NumPy, and PyTorch (both CPU and GPU).
    Essential for research reproducibility in machine learning experiments.

    Args:
        seed: Random seed value to use across all libraries. Defaults to 0.

    Returns:
        None

    Example:
        ```python
        set_random_seed(42)  # All subsequent random operations will be reproducible
        ```
    """
    # Set Python's built-in random module seed
    random.seed(seed)

    # Set NumPy random seed for array operations
    np.random.seed(seed)

    # Set PyTorch random seeds for CPU operations
    torch.manual_seed(seed)

    # Set PyTorch random seeds for CUDA GPU operations
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

    # Make PyTorch operations deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def deep_equal_dict(d1: Any, d2: Any) -> bool:
    """Recursively compare two data structures for deep equality.

    This function performs deep comparison of nested dictionaries, lists, and other
    data structures. It's primarily used for validating experiment configurations
    to ensure consistency between precomputed results and current settings.

    Args:
        d1: First data structure to compare (dict, list, or primitive type)
        d2: Second data structure to compare (dict, list, or primitive type)

    Returns:
        bool: True if the structures are deeply equal, False otherwise

    Example:
        ```python
        config1 = {"model": {"name": "gpt-4o-mini", "params": [1, 2, 3]}}
        config2 = {"model": {"name": "gpt-4o-mini", "params": [1, 2, 3]}}
        assert deep_equal_dict(config1, config2) == True
        ```
    """
    # Handle dictionary comparison
    if isinstance(d1, dict) and isinstance(d2, dict):
        # First check if keys match
        if d1.keys() != d2.keys():
            return False
        # Recursively compare all values
        return all(deep_equal_dict(d1[k], d2[k]) for k in d1)

    # Handle list comparison
    elif isinstance(d1, list) and isinstance(d2, list):
        # Check if lengths match
        if len(d1) != len(d2):
            return False
        # Recursively compare all elements
        return all(deep_equal_dict(i, j) for i, j in zip(d1, d2))

    # Handle primitive types and other objects
    else:
        return d1 == d2


# ============================================================================
# DATA CLASSES AND TYPE DEFINITIONS
# ============================================================================

@dataclass
class OpenAIResponse:
    """Standardized response wrapper for LLM API calls.

    This class provides a consistent interface for handling responses from different
    LLM providers (OpenAI, Fireworks) and different types of API calls (chat, embeddings).
    It includes token usage tracking for cost monitoring and rate limiting.

    Attributes:
        model_name: Name of the model used for the API call
        content: Response content (text for chat, embeddings list for embeddings)
        num_input_tokens: Number of tokens in the input/prompt
        num_output_tokens: Number of tokens generated (0 for embeddings)
    """
    model_name: str
    content: Any  # str for chat responses, list[float] for embeddings
    num_input_tokens: int
    num_output_tokens: int = 0


# ============================================================================
# LLM API FUNCTIONS
# ============================================================================

def call_openai_api(
    messages: list[dict[str, str]],
    model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: int = 0,
    seed: int = 0,
    max_tokens: int = 1024,
    retry_counts: int = 0,
    rate_limit_pct: float = 0.20,
    **kwargs,
) -> OpenAIResponse:
    """Call OpenAI or Fireworks API to generate chat completions with automatic rate limiting.

    This function provides a unified interface for calling both OpenAI and Fireworks APIs
    with built-in rate limiting, retry logic, and error handling. It automatically detects
    the provider based on the model name and handles API-specific differences.

    Args:
        messages: List of chat messages in OpenAI format (role, content)
        model_name: Model identifier (OpenAI models or "accounts/fireworks/..." for Fireworks)
        temperature: Sampling temperature (0-2, higher = more random)
        seed: Random seed for reproducible outputs (OpenAI only)
        max_tokens: Maximum tokens to generate in response
        retry_counts: Current retry attempt (used internally for recursion)
        rate_limit_pct: Trigger rate limiting when remaining capacity falls below this percentage
        **kwargs: Additional parameters passed to the API

    Returns:
        OpenAIResponse: Standardized response containing content and token usage

    Raises:
        Exception: After 5 retry attempts, re-raises the last exception

    Example:
        ```python
        response = call_openai_api(
            messages=[{"role": "user", "content": "Explain quantum computing"}],
            model_name="gpt-4o-mini-2024-07-18",
            temperature=0.7
        )
        print(f"Response: {response.content}")
        print(f"Tokens used: {response.num_input_tokens} in, {response.num_output_tokens} out")
        ```
    """
    try:
        # Choose API client based on model name
        if model_name.startswith("accounts/fireworks"):
            # Use Fireworks API for open-source models
            assert (
                fireworks_client is not None
            ), "Fireworks API key not found. Set FIREWORKS_API_KEY in .env"
            raw_response = fireworks_client.chat.completions.with_raw_response.create(
                model=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,  # type: ignore
            )
            # Note: Fireworks API does not support seed parameter
        else:
            # Use OpenAI API for GPT models
            raw_response = openai_client.chat.completions.with_raw_response.create(
                model=model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                messages=messages,  # type: ignore
            )

        # Extract rate limiting information from response headers
        response_headers = raw_response.headers
        remaining_requests = int(response_headers.get("x-ratelimit-remaining-requests", "1"))
        total_requests = int(response_headers.get("x-ratelimit-limit-requests", "1"))
        remaining_tokens = int(response_headers.get("x-ratelimit-remaining-tokens", "1"))
        total_tokens = int(response_headers.get("x-ratelimit-limit-tokens", "1"))

        # Calculate remaining capacity percentages
        remaining_req_pct = remaining_requests / total_requests
        remaining_tok_pct = remaining_tokens / total_tokens

        # Implement rate limiting to avoid hitting API limits
        if remaining_req_pct < rate_limit_pct or remaining_tok_pct < rate_limit_pct:
            # Get wait time from headers or use default
            wait_time = response_headers.get("x-ratelimit-reset-requests", 60)
            if isinstance(wait_time, str):
                if wait_time.endswith("ms"):
                    wait_time = int(wait_time[:-2]) / 1000
                elif wait_time.endswith("s"):
                    wait_time = int(wait_time[:-1])
                else:
                    logger.warning("Unknown time unit in x-ratelimit-reset-requests: %s", wait_time)
                    wait_time = 60

            logger.info(
                "Rate limit approaching for %s: %d/%d requests (%.2f%%) remaining. "
                "Waiting %d seconds",
                model_name, remaining_requests, total_requests,
                remaining_req_pct * 100, wait_time
            )
            time.sleep(wait_time)

        # Parse the successful response
        response = raw_response.parse()

    except Exception as e:
        # Implement exponential backoff retry logic
        if retry_counts >= 5:
            logger.error("Error in call_openai_api after 5 retries: %s", e)
            logger.error("Failed messages: %s", messages)
            raise e

        logger.warning(
            "Retrying call_openai_api after 60 seconds (attempt %d/5): %s",
            retry_counts + 1, str(e)
        )
        time.sleep(60)
        return call_openai_api(
            messages,
            model_name,
            temperature,
            seed,
            max_tokens,
            retry_counts=retry_counts + 1,
            rate_limit_pct=rate_limit_pct,
            **kwargs,
        )

    # Extract response content and token usage
    content = response.choices[0].message.content or ""
    return OpenAIResponse(
        model_name=model_name,
        content=content,
        num_input_tokens=response.usage.prompt_tokens if response.usage else 0,
        num_output_tokens=response.usage.completion_tokens if response.usage else 0,
    )


def call_openai_api_instructor(
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
    model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: int = 0,
    seed: int = 42,
    max_tokens: int = 1024,
    retry_counts: int = 0,
    **kwargs,
) -> OpenAIResponse:
    """Call OpenAI or Fireworks API with Instructor for structured output generation.

    This function uses the Instructor library to generate structured outputs that conform
    to Pydantic models. It's useful for extracting structured data from LLM responses,
    such as intent classification or entity extraction.

    Args:
        messages: List of chat messages in OpenAI format (role, content)
        response_model: Pydantic model class defining the expected response structure
        model_name: Model identifier (OpenAI models or "accounts/fireworks/..." for Fireworks)
        temperature: Sampling temperature (0-2, higher = more random)
        seed: Random seed for reproducible outputs (OpenAI only)
        max_tokens: Maximum tokens to generate in response
        retry_counts: Current retry attempt (used internally for recursion)
        **kwargs: Additional parameters passed to the API

    Returns:
        OpenAIResponse: Standardized response with structured content matching response_model

    Raises:
        Exception: After 5 retry attempts, re-raises the last exception

    Example:
        ```python
        from pydantic import BaseModel

        class Intent(BaseModel):
            category: str
            confidence: float

        response = call_openai_api_instructor(
            messages=[{"role": "user", "content": "I need a good restaurant"}],
            response_model=Intent,
            model_name="gpt-4o-mini-2024-07-18"
        )
        intent = response.content  # Intent object with category and confidence
        ```
    """
    try:
        # Choose API client based on model name
        if model_name.startswith("accounts/fireworks"):
            # Use Fireworks API with Instructor
            assert (
                fireworks_client_instructor is not None
            ), "Fireworks API key not found. Set FIREWORKS_API_KEY in .env"
            content, api_response = (
                fireworks_client_instructor.chat.completions.create_with_completion(
                    model=model_name,
                    response_model=response_model,  # type: ignore
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=messages,  # type: ignore
                )
            )
        else:
            # Use OpenAI API with Instructor
            content, api_response = (
                openai_client_instructor.chat.completions.create_with_completion(
                    model=model_name,
                    response_model=response_model,  # type: ignore
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed,
                    messages=messages,  # type: ignore
                )
            )
    except Exception as e:
        # Implement exponential backoff retry logic
        if retry_counts >= 5:
            logger.error("Error in call_openai_api_instructor after 5 retries: %s", e)
            logger.error("Failed messages: %s", messages)
            raise e

        logger.warning(
            "Retrying call_openai_api_instructor after 60 seconds (attempt %d/5): %s",
            retry_counts + 1, str(e)
        )
        time.sleep(60)
        return call_openai_api_instructor(
            messages,
            response_model,
            model_name,
            temperature,
            seed,
            max_tokens,
            retry_counts=retry_counts + 1,
            **kwargs,
        )

    # Return structured response
    return OpenAIResponse(
        model_name=model_name,
        content=content,
        num_input_tokens=api_response.usage.prompt_tokens if api_response.usage else 0,
        num_output_tokens=api_response.usage.completion_tokens if api_response.usage else 0,
    )


def call_openai_api_emb(text: str, model_name: str) -> OpenAIResponse:
    """Call OpenAI API to generate text embeddings.

    This function generates dense vector representations of text using OpenAI's
    embedding models. The embeddings can be used for semantic similarity,
    clustering, and retrieval applications.

    (Not used in the paper)

    Args:
        text: Input text to generate embeddings for
        model_name: OpenAI embedding model name (e.g., "text-embedding-ada-002")

    Returns:
        OpenAIResponse: Response with embedding vector in content field

    Example:
        ```python
        response = call_openai_api_emb(
            text="The restaurant has great Italian food",
            model_name="text-embedding-ada-002"
        )
        embedding = response.content  # List[float] with 1536 dimensions
        ```
    """
    response = openai_client.embeddings.create(input=text, model=model_name)
    content = response.data[0].embedding
    return OpenAIResponse(
        model_name=model_name,
        content=content,
        num_input_tokens=response.usage.prompt_tokens if response.usage else 0,
    )