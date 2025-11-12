"""SnipRec: Snippet-based Conversational Recommender System.

This module implements the main SnipRec recommender system, which uses Large Language Models
to extract atomic "snippets" from user-generated content (reviews) for recommendation.
The system combines multiple components:

1. Intent parsing: Extracts user preferences from conversation messages
2. Query expansion: Generates alternative phrasings and opposite preferences
3. Snippet retrieval: Uses FAISS index to find relevant review snippets
4. Validation: Employs NLI models to filter irrelevant snippets
5. Item scoring: Ranks items based on accumulated evidence from snippets
6. Response generation: Creates questions to refine user preferences

Usage:
    config = yaml.safe_load(open("config/recommender/sniprec/config.yaml"))
    recommender = LLMSnipRec(config)
    recommender.start_new_session()
    response = recommender.respond(conversation_messages)
"""

from collections import defaultdict
from string import Formatter
from typing import Any, Optional
from typing import Literal
import gzip
import json
import pickle
import time

from pydantic import BaseModel
from pydantic import Field
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
import faiss
import numpy as np
import pandas as pd
import torch

from utils import call_openai_api
from utils import call_openai_api_instructor


class Intent(BaseModel):
    """Represents a user intent extracted from conversation messages.

    An intent captures atomic user preferences or dislikes about specific aspects
    of items (e.g., cuisine type, price range, atmosphere). These are extracted
    from user responses using LLMs and used for snippet retrieval.

    Attributes:
        prop: Atomic proposition describing one specific aspect or quality.
              Can be factual (verifiable) or subjective (opinion-based).
        sentiment: Whether this represents a preference (desired) or dislike (to avoid).
    """
    prop: str = Field(
        description="prop is a simple short sentence about one specific aspect of information refined and extracted from the review text representing some factual information or some subjective comments, which by definition are the simplest kind of statements representing the possession of a quality by some specific, individual thing. If prop is determined to be a factual description, its content is typically a declarative statement that can be verified or proven to be true or false. If the prop is a subjective opinion, its content is usually a statement that typically consists of two key components: a target aspect and a sentimental text about the target."
    )
    sentiment: Literal["preference", "dislike"] = Field(
        description="sentiment is the user's preference or dislike expressed in this specific proposition with respect to the topics. If the prop expresses characteristics that the user prefers in a restaurant, it is marked as 'preference'. If the prop expresses characteristics the user wants to avoid, it is marked as 'dislike'."
    )


class IntentList(BaseModel):
    """Container for a list of intents extracted from a single user message."""
    intents: list[Intent]


def format_messages(messages: list[dict[str, str]]) -> str:
    """Convert dialog history from dictionary format to string format.

    This function transforms a conversation history from the API message format
    (list of role-content dictionaries) into a human-readable string format
    suitable for prompt construction.

    Args:
        messages: Dialog history where each turn contains 'role' and 'content' keys.
                  Roles are typically 'recommender' and 'seeker'.

    Returns:
        str: Formatted conversation string with each turn on a new line
             in the format "Role: content".

    Example:
        Input: [{"role": "recommender", "content": "Hello!"},
                {"role": "seeker", "content": "Hi there!"}]
        Output: "Recommender: Hello!\nSeeker: Hi there!"
    """
    context = []
    for turn in messages:
        role = turn["role"].capitalize()
        content = turn["content"]
        context.append(f"{role}: {content}")
    return "\n".join(context)


class ItemProfile(BaseModel):
    """Profile of an item with intent matching scores for ranking.

    This class represents an item (restaurant, book, etc.) with scores indicating
    how well it matches various user intents extracted from the conversation.
    It's used to rank items based on accumulated evidence from retrieval results.

    Attributes:
        id: Unique identifier for the item
        intent_matches: Dictionary mapping intent types to scoring information.
                       Each value contains 'positive_score' and 'negative_score'
                       representing evidence for and against the intent.
    """
    id: str
    intent_matches: dict = {}

    def calc_weight(self) -> float:
        """Calculate the overall score for this item based on intent matches.

        Returns:
            float: Weighted score based on positive and negative intent evidence.
                   Returns -inf if no intent matches exist (irrelevant item).
        """
        if len(self.intent_matches) == 0:  # No intent matches found
            return -np.inf  # Mark as irrelevant

        s = 0.0
        for intent_pair in self.intent_matches.values():
            # Calculate net score as difference between positive and negative evidence
            s += intent_pair["positive_score"] - intent_pair["negative_score"]
        return s


class OpenAITextEncoder:
    """Text encoder using OpenAI's embedding API.

    This encoder provides text embeddings using OpenAI's embedding models
    (e.g., text-embedding-3-small, text-embedding-ada-002). It tracks
    API usage for cost monitoring and supports normalization.

    (Not used in the paper)

    Attributes:
        model_name: Name of the OpenAI embedding model to use
        openai_usage: Dictionary tracking token usage by model
    """

    def __init__(self, model_name: str) -> None:
        """Initialize the OpenAI text encoder.

        Args:
            model_name: Name of the OpenAI embedding model (e.g., 'text-embedding-3-small')
        """
        self.model_name = model_name
        self.openai_usage = {}

    def __call__(self, intents: dict[str, list[str]], normalize: bool = True) -> dict[str, Any]:
        """Encode intent texts using OpenAI's embedding API.

        Args:
            intents: Dictionary mapping intent types ('preference', 'dislike') to lists of intent strings
            normalize: Whether to normalize embeddings to unit length

        Returns:
            Dictionary mapping intent types to embedding arrays

        Note:
            This method is not fully implemented in the current version.
        """
        raise NotImplementedError("OpenAI encoder not fully implemented")


class SentenceTransformerTextEncoder:
    """Text encoder using SentenceTransformers library.

    This encoder provides text embeddings using Hugging Face SentenceTransformers
    models (e.g., BAAI/bge-base-en-v1.5).

    Attributes:
        model_name: Name of the SentenceTransformer model
        sentence_transformer: The loaded SentenceTransformer model instance
    """

    def __init__(self, model_name: str, device_id: int = -1) -> None:
        """Initialize the SentenceTransformer encoder.

        Args:
            model_name: Name of the SentenceTransformer model (e.g., 'BAAI/bge-base-en-v1.5')
            device_id: GPU device ID (-1 for CPU, 0+ for specific GPU)
        """
        self.model_name = model_name
        if device_id >= 0:
            self.sentence_transformer = SentenceTransformer(
                model_name, device=f"cuda:{device_id}"
            )
        else:
            self.sentence_transformer = SentenceTransformer(model_name, device="cpu")

    def __call__(
        self, intents: dict[str, list[str]], normalize: bool = True
    ) -> dict[str, Any]:
        """Encode intent texts using SentenceTransformers.

        Args:
            intents: Dictionary mapping intent types ('preference', 'dislike') to lists of intent strings
            normalize: Whether to normalize embeddings to unit length

        Returns:
            Dictionary mapping intent types to embedding arrays (numpy.ndarray)
        """
        texts = list(intents["preference"]) + list(intents["dislike"])
        embedding = self.sentence_transformer.encode(
            texts, normalize_embeddings=normalize
        )
        embeddings = {
            "preference": embedding[: len(intents["preference"])],
            "dislike": embedding[len(intents["preference"]) :],
        }
        return embeddings


class FaissIndexRetriever:
    """FAISS-based retrieval system for snippet search.

    This class provides efficient similarity search using FAISS index for
    snippet-level retrieval. It maintains mappings between snippet IDs,
    item IDs, review IDs, and provides search functionality with optional
    exclusion of previously retrieved snippets.

    Attributes:
        config: Configuration dictionary containing file paths and parameters
        index: Loaded FAISS index for similarity search
        top_k: Number of top results to retrieve per query
        ids: Ordered list of snippet IDs corresponding to index positions
        id2idx: Mapping from snippet ID to index position
        id2iids: Mapping from snippet ID to associated item IDs
        iid2ids: Mapping from item ID to associated snippet IDs
        id2rids: Mapping from snippet ID to review IDs
        rid2ids: Mapping from review ID to snippet IDs
        snippets: Dictionary of snippet data by ID
        reviews: DataFrame containing review data
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the FAISS retriever.

        Args:
            config: Configuration dictionary containing paths to index,
                    snippet data, mappings, and retrieval parameters
        """
        self.config = config

        # Load the index
        start_time = time.time()
        print(f"Loading the index from {config['path_index']}...")
        self.index = faiss.read_index(config["path_index"])
        print(f"Done. Elapsed time: {time.time() - start_time:.2f} sec")

        self.top_k = config.get("top_k", 100)  # number of retrieved items

        # Load the IDs
        self.ids = []
        self.id2idx = {}
        with open(config["path_ids"], "rb") as f:
            self.ids = np.array(pickle.load(f))
            self.id2idx = {id: idx for idx, id in enumerate(self.ids)}

        # Load the mapping between IDs and item IDs (iids)
        self.id2iids = {}
        with open(config["path_id2iids"], "rb") as f:
            self.id2iids = pickle.load(f)
        self.iid2ids = {}
        with open(config["path_iid2ids"], "rb") as f:
            self.iid2ids = pickle.load(f)

        # Load the mapping between IDs and review IDs (rids)
        self.id2rids = {}
        with open(config["path_id2rids"], "rb") as f:
            self.id2rids = pickle.load(f)
        self.rid2id = {}
        with open(config["path_rid2ids"], "rb") as f:
            self.rid2ids = pickle.load(f)

        # Load the snippets and reviews for sanity check
        self.snippets = {}
        with gzip.open(config["path_snippets"], "rt") as f:
            for line in f:
                snippet = json.loads(line)
                self.snippets[snippet["id"]] = snippet
        self.reviews = pd.read_parquet(config["path_reviews"])
        if "review_id" in self.reviews:
            self.reviews = self.reviews.set_index("review_id")

    def search(
        self,
        query: dict[str, np.ndarray],
        query_texts: dict[str, list[str]],
        k: Optional[int] = None,
        retrieved_snippets: Optional[set[str]] = None,
    ) -> dict[str, dict[str, list[dict[str, str | float]]]]:
        """Retrieve similar snippets for the given query

        The has a list of dictionaries for "preference" and "dislike". Each dictionary contains the following:
        1. id: snippet ID
        2. score: cosine similarity score
        3. item_ids: list of item IDs associated with the snippet
        4. text: snippet text
        5. query: query text

        If `retrieved_snippets` (a set of snippet IDs) is provided, these snippets are excluded from the search.
        """
        if k is None:
            k = self.top_k
        results = {"preference": {}, "dislike": {}}  # intent_type -> intent -> snippets
        search_params = None
        if retrieved_snippets is not None and len(retrieved_snippets) > 0:
            included_indices = np.array(
                sorted(
                    [
                        idx
                        for sid, idx in self.id2idx.items()
                        if sid not in retrieved_snippets
                    ]
                )
            )
            subset_indices = faiss.IDSelectorArray(
                len(self.ids), faiss.swig_ptr(included_indices)
            )
            search_params = faiss.SearchParametersIVF(sel=subset_indices)  # type: ignore
        for intent_type, embs in query.items():  # intent_type = preference | dislike
            assert len(embs.shape) == 2
            if search_params is None:
                distances, indices = self.index.search(embs, k)
            else:
                # Exclude retrieved snippets
                distances, indices = self.index.search(embs, k, params=search_params)
            for intent_idx, intent_text in enumerate(query_texts[intent_type]):
                retrieved_snippets = [
                    {
                        "id": self.ids[idx],
                        "score": dist,
                        "item_ids": self.id2iids[self.ids[idx]],
                        "text": self.snippets[self.ids[idx]]["prop"]["Proposition"],
                        "query": intent_text,
                    }
                    for dist, idx in zip(distances[intent_idx], indices[intent_idx])
                ] # type: ignore
                # Sort by score
                results[intent_type][intent_text] = sorted(
                    retrieved_snippets, key=lambda x: -x["score"] # type: ignore
                ) # type: ignore

        return results

    def get_embeddings(
        self,
        item_ids: Optional[set[str]] = None,
        exclude_ids: Optional[set[str]] = None,
    ) -> dict[str, np.ndarray]:
        """Return the embeddings of all items in the index"""
        embs = self.index.reconstruct_n(0, len(self.ids))

        include_indices = set(range(embs.shape[0]))
        if item_ids is not None:
            include_indices = set(
                [
                    self.id2idx[sid]
                    for item_id in item_ids
                    for sid in self.iid2ids[item_id]
                ]
            )
        if exclude_ids is not None:
            include_indices -= set([self.id2idx[sid] for sid in exclude_ids])
        include_indices = sorted(list(include_indices))
        return {"embeddings": embs[include_indices], "ids": self.ids[include_indices]} # type: ignore

    def get_num_candidates(self) -> int:
        """Return the number of item candidates in the index"""
        return len(self.iid2ids)


class LLMQueryParser:
    """LLM-based query parser for extracting user intents.

    This class uses Large Language Models to parse user messages and extract
    structured intents (preferences and dislikes) that can be used for
    snippet retrieval. It supports both OpenAI and Fireworks APIs.

    Attributes:
        config: Configuration dictionary
        model_name: Name of the LLM model to use
        system_message: System prompt for intent extraction
        prompt: User prompt template
        openai_params: Additional parameters for API calls
        openai_usage: Dictionary tracking API usage for cost monitoring
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the query parser.

        Args:
            config: Configuration dictionary containing model settings,
                    prompts, and API parameters
        """
        self.config = config

        # Set up OpenAI API client
        # assert config.get("type") == "openai"
        assert config.get("type") in {"openai", "fireworks"}
        self.model_name = config["model_name"]
        self.system_message = config["system_message"].strip()
        self.prompt = config["prompt"].strip()
        self.openai_params = config.get("params", {})
        self.openai_usage = {}

    def parse(
        self,
        query: str,
        question: Optional[str] = None,
        intent_history: Optional[dict[str, list[str]]] = None,
    ) -> dict[str, dict[str, list[str]] | str | int]:
        """Parse user query into structured intents.

        Args:
            query: User message to parse for intents
            question: Optional system question for context
            intent_history: Optional history of previous intents

        Returns:
            Dictionary containing extracted intents, token usage, and timing info
        """
        running_times = {module: 0 for module in ["total", "api"]}
        start_time = time.time()
        params = {}
        for parsed_item in Formatter().parse(self.prompt):
            if parsed_item[1] is None:  # no key
                continue
            key = parsed_item[1]
            if key in {"query", "response"}:
                params[key] = query
            if key == "question":
                assert question is not None
                params[key] = question
            if key == "intents":
                if not isinstance(intent_history, dict):
                    params[key] = "None"
                    continue
                if (
                    len(intent_history["preference"]) == 0
                    and len(intent_history["dislike"]) == 0
                ):
                    params[key] = "None"
                    continue
                for polarity in ["preference", "dislike"]:
                    if len(intent_history[polarity]) == 0:
                        continue
                    params[key] = "\n"
                    params[key] += f"    - {polarity}\n"
                    for intent in intent_history[polarity]:
                        params[key] += f"        - {intent}\n"
        prompt = self.prompt.format(**params)
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt},
        ]

        start_time_api = time.time()
        response = call_openai_api_instructor(
            messages,
            response_model=IntentList,
            model_name=self.model_name,
            **self.openai_params,
        )
        running_times["api"] = time.time() - start_time_api  # type: ignore

        # Record the usage
        if response.model_name not in self.openai_usage:
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        self.openai_usage[response.model_name][
            "num_input_tokens"
        ] += response.num_input_tokens
        self.openai_usage[response.model_name][
            "num_output_tokens"
        ] += response.num_output_tokens

        intents = response.content.intents

        # Split them into two groups: preference and dislike
        content = {
            "preference": [
                intent.prop for intent in intents if intent.sentiment == "preference"
            ],
            "dislike": [
                intent.prop for intent in intents if intent.sentiment == "dislike"
            ],
        }

        running_times["total"] = time.time() - start_time  # type: ignore

        return {
            "content": content,
            "model_name": response.model_name,
            "num_input_tokens": response.num_input_tokens,
            "num_output_tokens": response.num_output_tokens,
            "running_times": running_times,  # type: ignore
        }


class LLMQueryExpander:
    """LLM-based query expander for generating intent variations.

    This class uses Large Language Models to expand user intents by generating
    alternative phrasings, synonyms, and opposite preferences. This helps
    improve recall in snippet retrieval by capturing semantic variations.

    Attributes:
        config: Configuration dictionary
        model_name: Name of the LLM model to use
        system_message: System prompt for query expansion
        prompt: User prompt template
        openai_params: Additional parameters for API calls
        openai_usage: Dictionary tracking API usage for cost monitoring
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the query expander.

        Args:
            config: Configuration dictionary containing model settings,
                    expansion prompts, and API parameters
        """
        self.config = config

        # Set up OpenAI API client
        # assert config.get("type") == "openai"
        assert config.get("type") in {"openai", "fireworks"}
        self.model_name = config["model_name"]
        self.system_message = config["system_message"].strip()
        self.prompt = config["prompt"].strip()
        self.openai_params = config.get("params", {})
        self.openai_usage = {}

    def expand(self, query: str) -> dict[str, str | int]:
        """Expand a query string into alternative phrasings.

        Args:
            query: Input query string to expand

        Returns:
            Dictionary containing expanded message, token usage, and timing info
        """
        running_times = {module: 0 for module in ["total", "api"]}
        start_time = time.time()

        # Prepare the prompt
        prompt = self.prompt.format(sentence=query)
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt},
        ]

        # Call the OpenAI API
        start_time_api = time.time()
        response = call_openai_api(messages, self.model_name, **self.openai_params)
        running_times["api"] = time.time() - start_time_api  # type: ignore
        running_times["total"] = time.time() - start_time  # type: ignore

        # Record the usage
        if response.model_name not in self.openai_usage:
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        self.openai_usage[response.model_name][
            "num_input_tokens"
        ] += response.num_input_tokens
        self.openai_usage[response.model_name][
            "num_output_tokens"
        ] += response.num_output_tokens

        return {
            "message": response.content,
            "num_input_tokens": response.num_input_tokens,
            "num_output_tokens": response.num_output_tokens,
            "running_times": running_times,  # type: ignore
        }


class HFNLISnippetValidator:
    """Hugging Face NLI-based snippet validator for filtering irrelevant results.

    This class uses pre-trained Natural Language Inference (NLI) models to validate
    retrieved snippets by checking if the snippet content entails the user query.
    It supports two modes: filtering (dropping invalid snippets) and reranking
    (reordering based on entailment scores).

    Attributes:
        config: Configuration dictionary
        mode: Validation mode ('filtering' or 'reranking')
        min_entailment: Minimum entailment score threshold
        model_name: Name of the Hugging Face NLI model
        nli_model: Loaded NLI model for inference
        tokenizer: Tokenizer for the NLI model
        batch_size: Batch size for processing snippets
        device_id: GPU device ID for model inference
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize the NLI validator.

        Args:
            config: Configuration dictionary containing model settings,
                    validation mode, and device configuration
        """
        self.config = config

        self.mode = config.get("mode", "filtering")
        # Mode:
        ## filtering: drop invalid snippets, do not rerank
        ## reranking: rerank snippets based on the validation result, drop snippets when min_entailment is provided
        self.min_entailment = config.get("min_entailment", 0)

        self.model_name = config["model_name"]
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )
        self.nli_model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.batch_size = config.get("batch_size", 32)

        self.device_id = config.get("device_id", -1)
        if torch.cuda.is_available() and self.device_id >= 0:
            self.nli_model.to(self.device_id)

    def validate(
        self, snippets: dict[str, dict[str, list[dict[str, str | float]]]]
    ) -> dict[str, dict[str, list[dict[str, str | float]]]]:
        """Validate retrieved snippets using NLI model.

        Args:
            snippets: Nested dictionary with structure
                     {intent_type: {intent_text: [snippet_dict]}}

        Returns:
            Filtered/reranked snippets in the same format as input
        """
        # Collect the snippets
        all_snippets = []
        index_ranges = {}
        for intent_type in ["preference", "dislike"]:
            for intent_text in snippets[intent_type].keys():
                start_idx = len(all_snippets)
                all_snippets += snippets[intent_type][intent_text]
                end_idx = len(all_snippets)
                index_ranges[(intent_type, intent_text)] = (start_idx, end_idx)

        batches = [
            all_snippets[i : i + self.batch_size]
            for i in range(0, len(all_snippets), self.batch_size)
        ]

        entail_probs, label_indices = [], []
        with torch.no_grad():
            for batch in batches:
                premise = [snippet["text"] for snippet in batch]
                hypothesis = [snippet["query"] for snippet in batch]
                input_pairs = self.tokenizer.batch_encode_plus(
                    list(zip(premise, hypothesis)),
                    max_length=self.tokenizer.model_max_length,
                    return_token_type_ids=True,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                )
                if self.device_id >= 0:
                    for key, value in input_pairs.items():
                        input_pairs[key] = value.to(self.device_id)
                outputs = self.nli_model(
                    input_ids=input_pairs["input_ids"],
                    attention_mask=input_pairs["attention_mask"],
                    token_type_ids=input_pairs["token_type_ids"],
                    labels=None,
                )
                probs = outputs.logits.softmax(dim=1)
                entail_probs += probs[:, 0].tolist()
                label_indices += outputs.logits.argmax(dim=1).tolist()
        all_snippets_with_preds = list(zip(all_snippets, entail_probs, label_indices))

        # Add entailment probability to the snippets
        for snippet, prob, label in all_snippets_with_preds:
            snippet["entailment"] = prob

        results = {"preference": {}, "dislike": {}}  # intent_type -> intent -> snippets
        if self.mode == "filtering":
            for (intent_type, intent_text), (
                start_idx,
                end_idx,
            ) in index_ranges.items():
                snippets_with_preds = all_snippets_with_preds[start_idx:end_idx]
                results[intent_type][intent_text] = [
                    snippet
                    for snippet, prob, label in snippets_with_preds
                    if label == 0 and prob >= self.min_entailment
                ]
                # Label 0 means entailment (TODO: use model.config to get the correct index)
        elif self.mode == "reranking":
            for (intent_type, intent_text), (
                start_idx,
                end_idx,
            ) in index_ranges.items():
                snippets_with_preds = all_snippets_with_preds[start_idx:end_idx]
                sorted_snippets_with_preds = sorted(
                    snippets_with_preds, key=lambda x: -x[1]
                )
                results[intent_type][intent_text] = [
                    snippet
                    for snippet, prob, label in sorted_snippets_with_preds
                    if prob >= self.min_entailment
                ]
        return results


class LLMSnipRec:
    """Main SnipRec recommender system implementation.

    This is the core class that implements the SnipRec conversational recommender
    system using snippet-based retrieval and LLM-powered components. It integrates
    intent parsing, query expansion, snippet retrieval, validation, item scoring,
    and response generation into a unified recommendation pipeline.

    The system works by:
    1. Parsing user messages to extract intents (preferences/dislikes)
    2. Expanding intents using LLMs to improve recall
    3. Retrieving relevant snippets using FAISS similarity search
    4. Validating snippets using NLI models to filter irrelevant results
    5. Scoring items based on accumulated snippet evidence
    6. Generating questions to refine user preferences

    Attributes:
        config: Configuration dictionary containing all component settings
        type: Recommender type (e.g., 'model_ask')
        openai_model_name: Name of LLM for response generation
        system_message: System prompt for response generation
        response_prompt: User prompt template for responses
        openai_params: Additional parameters for LLM API calls
        openai_usage: Dictionary tracking API usage across models
        query_parser: LLM-based intent parser
        query_expanders: Dictionary of query expansion models
        encoder: Text encoder for embedding generation
        index: FAISS index for snippet retrieval
        validator: NLI-based snippet validator
        scorer_type: Method for scoring items ('RRF', 'normalized-cos-sim')
        rrf_k: Parameter for Reciprocal Rank Fusion scoring
        intents: Current session's extracted intents
        retrieved_snippets: Set of snippet IDs retrieved in current session
        scored_items: Dictionary of items with their relevance scores
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the SnipRec recommender system.

        Args:
            config: Configuration dictionary containing settings for all
                    components (LLM, parser, expander, encoder, index, validator, scorer)
        """
        self.config = config
        self.type = config.get("type", "model_ask")  # Response generation type

        # Set up OpenAI API client for response generation
        assert "llm" in config
        llm_config = config["llm"]
        # Support both OpenAI and Fireworks APIs
        assert llm_config.get("type") in {"openai", "fireworks"}
        self.openai_model_name = llm_config["model_name"]  # Model for generating responses
        self.system_message = llm_config["system_message"]  # System prompt
        self.response_prompt = llm_config["prompt"]  # User prompt template
        self.openai_params = llm_config.get("params", {})  # Additional model parameters
        self.openai_usage = {}  # Track API usage for cost monitoring

        # Set up intent parser for extracting user preferences
        if (
            config["query_parser"]["type"] == "openai"
            or config["query_parser"]["type"] == "fireworks"
        ):
            self.query_parser = LLMQueryParser(config["query_parser"])
        else:
            raise ValueError(
                f"Unsupported query parser type: {config['query_parser']['type']}"
            )

        # Set up query expanders for generating intent variations (optional)
        self.query_expanders = {}
        if config.get("query_expander"):
            assert isinstance(config["query_expander"], dict)
            for expand_type, expander_config in config["query_expander"].items():
                self.query_expanders[expand_type] = LLMQueryExpander(expander_config)

        # Set up text encoder for converting intents to embeddings
        assert "encoder" in config
        encoder_config = config["encoder"]
        if encoder_config["type"] == "openai":
            self.encoder = OpenAITextEncoder(encoder_config["model_name"])
        elif encoder_config["type"] == "sentence-transformer":
            self.encoder = SentenceTransformerTextEncoder(
                encoder_config["model_name"], device_id=config.get("device_id", -1)
            )
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_config['type']}")

        # Set up FAISS index for snippet retrieval
        assert "index" in config
        index_config = config["index"]
        if index_config["type"] == "faiss":
            self.index = FaissIndexRetriever(index_config)
        else:
            raise ValueError(f"Unsupported index type: {index_config['type']}")

        # Set up NLI validator for filtering irrelevant snippets
        assert "validator" in config
        validator_config = config["validator"]
        validator_config["device_id"] = config.get("device_id", -1)  # Share GPU with other components
        if validator_config["type"] == "huggingface-nli":
            self.validator = HFNLISnippetValidator(config["validator"])
        else:
            raise ValueError(f"Unsupported validator type: {validator_config['type']}")

        # Set up item scoring method
        scorer_config = config.get("scorer", {})
        self.scorer_type = scorer_config.get("type", "raw_counts")
        if self.scorer_type == "RRF":  # Reciprocal Rank Fusion scoring
            self.rrf_k = scorer_config.get("k", 60)  # RRF parameter for rank weighting
        elif self.scorer_type == "normalized-cos-sim":
            pass  # Normalized cosine similarity scoring

        # Initialize session state
        self.intents = {"preference": [], "dislike": []}  # Accumulated user intents
        self.retrieved_snippets = set()  # Track retrieved snippets to avoid duplicates
        self.scored_items = {}  # Items with their relevance scores

    def start_new_session(self):
        """Reset the recommender state for a new user session.

        Clears all accumulated intents, retrieved snippets, and item scores
        to begin fresh recommendation for a new user conversation.
        """
        self.intents = {"preference": [], "dislike": []}  # Clear accumulated intents
        self.retrieved_snippets = set()  # Clear snippet retrieval history
        self.scored_items = {}  # Clear item relevance scores

    def respond(
        self, messages: list[dict[str, str]], retrieval_only: bool = False
    ) -> dict[str, Any]:
        """Responds to a message by parsing intents, expanding queries, retrieving relevant snippets,
        validating them, scoring items, and ogenerating a response.
        Args:
            messages (list[dict[str, str]]): A list of message dictionaries, where each dictionary contains
                                             a "content" key with the message text.
            retrieval_only (bool, optional): If True, only retrieves and scores items without generating a response.
                                             Defaults to False.
        Returns:
            dict[str, Any]: A dictionary containing the response message, scored items, token usage, extracted intents,
                            and running times for each processing module.
        """
        # Extract the latest conversation turn
        system_question = messages[-2]["content"]  # Recommender's previous question
        user_message = messages[-1]["content"]  # User's response to analyze

        # Initialize timing trackers for performance monitoring
        running_times = {
            module: 0
            for module in [
                "parser",      # Intent extraction from user message
                "parser/api",  # API calls within parser
                "expander",    # Query expansion for better recall
                "expander/api", # API calls within expander
                "retriever",   # Snippet similarity search
                "validator",   # NLI-based snippet filtering
                "scorer",      # Item relevance scoring
                "responder",   # Response generation
                "responder/api", # API calls for response generation
            ]
        }

        # STEP 1: Parse user message into structured intents (preferences/dislikes)
        parsing_result = self.query_parser.parse(
            user_message, question=system_question, intent_history=self.intents
        )
        intents: dict[str, list] = parsing_result["content"]  # type: ignore

        # Update performance metrics and API usage tracking
        running_times["parser"] = parsing_result["running_times"]["total"]  # type: ignore
        running_times["parser/api"] = parsing_result["running_times"]["api"]  # type: ignore
        # Track API usage for cost monitoring across models
        model_name = parsing_result["model_name"]
        if model_name not in self.openai_usage:
            self.openai_usage[model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        self.openai_usage[model_name]["num_input_tokens"] += parsing_result[
            "num_input_tokens"
        ]
        self.openai_usage[model_name]["num_output_tokens"] += parsing_result[
            "num_output_tokens"
        ]

        # Handle case where no intents were extracted - generate clarifying question
        if len(intents.get("preference", [])) == 0 and len(intents.get("dislike", [])) == 0:
            if retrieval_only:
                # Return empty results for retrieval-only mode
                return {
                    "message": None,
                    "scored_items": self.scored_items,
                    "num_input_tokens": 0,
                    "num_output_tokens": 0,
                    "extracted_intents": "",
                    "running_times": running_times,
                }
            # Generate a question to extract more information
            start_time = time.time()
            if self.type == "model_ask":
                response = self.ask_by_model(messages)
            else:
                raise ValueError(f"Unsupported type: {self.type}")
            running_times["responder"] = response["running_times"]["total"]
            running_times["responder/api"] = response["running_times"]["api"]

            # Include empty results and return
            response["scored_items"] = self.scored_items
            response["extracted_intents"] = ""
            response["running_times"] = running_times
            return response

        # STEP 2: Accumulate intents across conversation turns
        for key in intents:
            self.intents[key] += intents[key]

        # STEP 3: Expand queries to improve retrieval recall
        start_time = time.time()
        intent_groups = defaultdict(set)  # Track related intents to avoid duplicates
        new_intents = {"preference": [], "dislike": []}  # Store expanded intents

        for intent_polarity in intents.keys():
            if not self.query_expanders:  # Skip expansion if no expanders configured
                for intent in intents[intent_polarity]:
                    expanded_intent = intent  # Use original intent as-is
                    intent_group = (intent, expanded_intent)
                    # Track intent relationships for deduplication
                    intent_groups[intent].add(intent_group)
                    intent_groups[expanded_intent].add(intent_group)
                    new_intents[intent_polarity].append(expanded_intent)
            else:
                # Generate alternative phrasings using LLM expanders
                for expand_type, expander in self.query_expanders.items():
                    for intent in intents[intent_polarity]:
                        # Generate expanded versions of the intent
                        expanded_message = expander.expand(intent)

                        # Track expansion API usage
                        running_times["expander/api"] += expanded_message[
                            "running_times"
                        ]["api"]
                        if expander.model_name not in self.openai_usage:
                            self.openai_usage[expander.model_name] = {
                                "num_input_tokens": 0,
                                "num_output_tokens": 0,
                            }
                        self.openai_usage[expander.model_name][
                            "num_input_tokens"
                        ] += expanded_message["num_input_tokens"]
                        self.openai_usage[expander.model_name][
                            "num_output_tokens"
                        ] += expanded_message["num_output_tokens"]
                        # Save the expanded message
                        if expand_type == "opposite":
                            expanded_intent = expanded_message["message"]
                            intent_group = (intent, expanded_intent)
                            intent_groups[intent].add(intent_group)
                            intent_groups[expanded_intent].add(intent_group)
                            if intent_polarity == "preference":
                                new_intents["dislike"].append(expanded_intent)
                            else:
                                new_intents["preference"].append(expanded_intent)
                        elif expand_type in ["support", "paraphrase", "co-occur"]:
                            expanded_intent = expanded_message["message"]
                            intent_group = (intent, expanded_intent)
                            intent_groups[intent].add(intent_group)
                            intent_groups[expanded_intent].add(intent_group)
                            new_intents[intent_polarity].append(expanded_intent)

        # # Sanity-check
        # print("Message", user_message)
        # print("Extracted intents:", intents)
        # print("Expanded intents:", new_intents)
        # print()

        intents["preference"] += new_intents["preference"]
        intents["dislike"] += new_intents["dislike"]

        intents["preference"] = sorted(list(set(intents["preference"])))
        intents["dislike"] = sorted(list(set(intents["dislike"])))

        running_times["expander"] = time.time() - start_time  # type: ignore

        # Retrieve relevant snippets (allowing repeated retrieval)
        start_time = time.time()
        intents_emb = self.encoder(intents, normalize=True)
        retrieved_snippets = self.index.search(intents_emb, intents)
        running_times["retriever"] = time.time() - start_time  # type: ignore

        # Filter snippets
        start_time = time.time()
        filtered_snippets = self.validator.validate(retrieved_snippets)
        running_times["validator"] = time.time() - start_time  # type: ignore

        # Update the item scores
        ## Assumption: filtered_snippets are sorted. The first snippet is the most relevant.
        start_time = time.time()
        for intent_polarity in filtered_snippets.keys():
            for intent_text, snippets in filtered_snippets[intent_polarity].items():
                if len(snippets) == 0:
                    continue
                scores = [snippet["score"] for snippet in snippets]
                max_score, min_score = max(scores), min(scores)
                evaluated_item_intent_pairs = set()
                for rank, snippet in enumerate(snippets):
                    self.retrieved_snippets.add(snippet["id"])
                    weight = 1
                    if self.scorer_type == "RRF":
                        weight = 1 / (self.rrf_k + rank)
                    elif self.scorer_type == "normalized-cos-sim":
                        weight = (snippet["score"] - min_score) / (  # type: ignore
                            max_score - min_score  # type: ignore
                        )

                    for item_id in snippet["item_ids"]:  # type: ignore
                        if item_id not in self.scored_items:
                            self.scored_items[item_id] = ItemProfile(id=item_id)
                        item_intent_pair = (item_id, intent_text)
                        if item_intent_pair in evaluated_item_intent_pairs:
                            # Do not use lower-ranked snippets for the same item-intent pair
                            continue
                        evaluated_item_intent_pairs.add(item_intent_pair)
                        for intent_group in intent_groups[intent_text]:
                            if (
                                intent_group
                                not in self.scored_items[item_id].intent_matches
                            ):
                                self.scored_items[item_id].intent_matches[
                                    intent_group
                                ] = {
                                    "positive_score": 0,
                                    "negative_score": 0,
                                }
                            if intent_polarity == "preference":
                                self.scored_items[item_id].intent_matches[intent_group][
                                    "positive_score"
                                ] += weight
                            else:
                                self.scored_items[item_id].intent_matches[intent_group][
                                    "negative_score"
                                ] += weight
        running_times["scorer"] = time.time() - start_time  # type: ignore

        if retrieval_only:
            return {
                "message": None,
                "scored_items": self.scored_items,
                "num_input_tokens": 0,
                "num_output_tokens": 0,
                "extracted_intents": str(intents),
                "running_times": running_times,
            }

        # Generate a response (question)
        start_time = time.time()
        if self.type == "model_ask":
            response = self.ask_by_model(messages)
        else:
            raise ValueError(f"Unsupported type: {self.type}")
        running_times["responder"] = response["running_times"]["total"]
        running_times["responder/api"] = response["running_times"]["api"]

        # Save the scored items
        response["scored_items"] = self.scored_items

        # Logging
        response["extracted_intents"] = str(intents)
        response["running_times"] = running_times

        # print("System:", response["message"])  # sanity check
        return response

    def ask_by_model(self, messages: list[dict[str, str]]):
        """Generate a conversational response using the configured LLM.

        This method formats the conversation history and generates a question
        using the OpenAI API.

        Args:
            messages: List of conversation messages with 'role' and 'content' keys

        Returns:
            Dictionary containing the generated response, token usage, and timing info
        """
        running_times = {"total": 0, "api": 0}
        start_time = time.time()

        # Prepare the prompt
        params = {}
        for parsed_item in Formatter().parse(self.response_prompt):
            if parsed_item[1] is None:  # no key
                continue
            key = parsed_item[1]
            if key == "context":
                params[key] = format_messages(messages)
        prompt = self.response_prompt.format(**params)
        # print(prompt)
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt},
        ]

        # Call the OpenAI API
        star_time_api = time.time()
        response = call_openai_api(
            messages, self.openai_model_name, **self.openai_params
        )
        running_times["api"] = time.time() - star_time_api  # type: ignore
        running_times["total"] = time.time() - start_time  # type: ignore

        # Record the usage
        if response.model_name not in self.openai_usage:
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        self.openai_usage[response.model_name][
            "num_input_tokens"
        ] += response.num_input_tokens
        self.openai_usage[response.model_name][
            "num_output_tokens"
        ] += response.num_output_tokens

        return {
            "message": response.content,
            "num_input_tokens": response.num_input_tokens,
            "num_output_tokens": response.num_output_tokens,
            "running_times": running_times,
        }

    def get_num_candidates(self) -> int:
        """Return the number of item candidates in the index"""
        return self.index.get_num_candidates()
