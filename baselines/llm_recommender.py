"""Baseline Recommender System Implementation.

This module implements baseline recommender systems for comparison with the main
SnipRec approach. It supports three types of baseline retrieval methods:

1. Document-based: Uses entire reviews as retrieval units via LlamaIndex
2. Sentence-based: Uses individual sentences from reviews via FAISS
3. Snippet-based: Uses extracted snippets (simplified version without validation)

The module includes:
- Text encoders for OpenAI and SentenceTransformer embeddings
- FAISS-based and LlamaIndex-based retrieval systems
- LLM-based conversation generation for recommender responses
- Item profiling and scoring mechanisms
"""

from string import Formatter
from typing import Any, Optional
import gzip
import json
import pickle
import time

from llama_index.core import load_index_from_storage
from llama_index.core import Settings
from llama_index.core import StorageContext
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd

from utils import call_openai_api
from utils import call_openai_api_emb


def format_messages(messages: list[dict[str, str]]) -> str:
    """Convert dialog history (messages) in the dict format to str

    Args:
        messages (list[dict[str, str]]): Dialog history. Each turn has two keys: "role" and "content".

    Returns:
        str: Converted dialog history in the str format
    """
    context = []
    for turn in messages:
        # Capitalize role (e.g., 'user' -> 'User', 'assistant' -> 'Assistant')
        role = turn["role"].capitalize()
        content = turn["content"]
        # Format each turn as "Role: content"
        context.append(f"{role}: {content}")
    # Join all turns with newlines to create conversation history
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
    intent_matches: dict[str, dict[str, float]] = {}

    def calc_weight(self) -> float:
        """Calculate the overall relevance score for this item.

        The weight is computed as the sum of (positive_score - negative_score)
        across all intent matches. Items with no matches are considered irrelevant.

        Returns:
            float: Overall relevance score. -inf if no intent matches exist,
                   otherwise sum of positive minus negative scores.
        """
        # Items with no intent matches are considered irrelevant
        if len(self.intent_matches) == 0:
            return -np.inf  # Mark as irrelevant for ranking

        total_score = 0.0
        # Sum up the net score (positive - negative) for each intent
        for intent_pair in self.intent_matches.values():
            # Net evidence = positive evidence - negative evidence
            total_score += intent_pair["positive_score"] - intent_pair["negative_score"]
        return total_score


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
            model_name: OpenAI embedding model name (e.g., 'text-embedding-3-small')
        """
        self.model_name = model_name
        self.openai_usage: dict[str, dict[str, int]] = {}

    def __call__(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode text into embeddings using OpenAI API.

        Args:
            text: Input text to encode
            normalize: Whether to normalize the resulting embedding vector

        Returns:
            numpy.ndarray: Embedding vector for the input text

        Note:
            This method makes an API call to OpenAI and tracks token usage.
        """
        # Call OpenAI embedding API
        response = call_openai_api_emb(text, self.model_name)

        # Record API usage for cost tracking
        if response.model_name not in self.openai_usage:
            # Initialize usage tracking for this model
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
            }
        # Accumulate token usage
        self.openai_usage[response.model_name][
            "num_input_tokens"
        ] += response.num_input_tokens

        # Convert embedding response to numpy array
        embedding = np.array(response.content)
        if normalize:
            # Normalize to unit vector for consistent similarity computation
            if len(embedding.shape) == 1:
                # Single embedding vector
                embedding /= np.linalg.norm(embedding)
            else:
                # Batch of embedding vectors
                embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding


class SentenceTransformerTextEncoder:
    """Text encoder using SentenceTransformers library.

    This encoder provides text embeddings using Hugging Face SentenceTransformers
    models (e.g., BAAI/bge-base-en-v1.5). It supports both CPU and GPU execution
    and is typically faster and more cost-effective than API-based encoders.

    Attributes:
        model_name: Name of the SentenceTransformer model
        sentence_transformer: The loaded SentenceTransformer model instance
    """

    def __init__(self, model_name: str, device_id: int = -1) -> None:
        """Initialize the SentenceTransformer text encoder.

        Args:
            model_name: Name of the SentenceTransformer model to use
            device_id: GPU device ID to use. -1 for CPU, >=0 for specific GPU
        """
        self.model_name = model_name
        if device_id >= 0:
            self.sentence_transformer = SentenceTransformer(
                model_name, device=f"cuda:{device_id}"
            )
        else:
            self.sentence_transformer = SentenceTransformer(model_name, device="cpu")

    def __call__(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode text into embeddings using SentenceTransformers.

        Args:
            text: Input text to encode
            normalize: Whether to normalize the resulting embedding vector

        Returns:
            numpy.ndarray: Embedding vector for the input text
        """
        # Use SentenceTransformer to encode text
        embedding = self.sentence_transformer.encode(
            text, normalize_embeddings=normalize
        )

        # Additional normalization (redundant if normalize_embeddings=True)
        if normalize:
            embedding /= np.linalg.norm(embedding)  # type: ignore
        return embedding  # type: ignore


class FaissIndexRetriever:
    """FAISS-based retrieval system for sentences, or snippets.

    This class provides efficient similarity search using FAISS index for
    different text granularities (sentences, snippets) and maintains
    mappings between various IDs (review IDs, item IDs, etc.).
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the FAISS retriever.

        Args:
            config: Configuration dictionary containing paths to index, IDs,
                    and other required files
        """
        self.config = config

        # Load the pre-built FAISS index from disk
        self.index = faiss.read_index(config["path_index"])
        # Retrieval granularity: "document", "sentence", or "snippet"
        self.target = config.get("target", "document")
        # Number of top results to retrieve
        self.top_k = config["top_k"]

        # Load the ordered list of IDs that correspond to index positions
        self.ids = []
        self.id2idx = {}  # Mapping from ID to index position
        with open(config["path_ids"], "rb") as f:
            self.ids = pickle.load(f)
            # Create reverse mapping for fast lookup
            self.id2idx = {id: idx for idx, id in enumerate(self.ids)}

        # Load mappings between different ID types
        # ID -> Item IDs: Maps text unit IDs to the items they mention
        self.id2iids = {}
        with open(config["path_id2iids"], "rb") as f:
            self.id2iids = pickle.load(f)

        # Document-level mappings (item ID -> document ID)
        if "path_iid2id" in config:  # for document-level retrieval
            self.iid2id = {}
            with open(config["path_iid2id"], "rb") as f:
                self.iid2id = pickle.load(f)

        # Sentence/snippet-level mappings (item ID -> list of text unit IDs)
        if "path_iid2ids" in config:  # for sentence/snippet retrieval
            self.iid2ids = {}
            with open(config["path_iid2ids"], "rb") as f:
                self.iid2ids = pickle.load(f)

        # Load mappings between text unit IDs and review IDs
        # These are used to trace back to original reviews for context
        self.id2rids = {}  # Text unit ID -> Review IDs
        if "path_id2rids" in config:
            with open(config["path_id2rids"], "rb") as f:
                self.id2rids = pickle.load(f)

        self.rid2ids = {}  # Review ID -> Text unit IDs
        if "path_rid2ids" in config:
            with open(config["path_rid2ids"], "rb") as f:
                self.rid2ids = pickle.load(f)

        # Load actual text content for different retrieval targets
        # Sentences: For sentence-level retrieval
        self.sentences = {}
        if "path_sentences" in config:  # for target = sentence
            with gzip.open(config["path_sentences"], "rt") as f:
                for line in f:
                    sentence = json.loads(line)
                    self.sentences[sentence["id"]] = sentence

        # Snippets: For snippet-level retrieval
        self.snippets = {}
        if "path_snippets" in config:  # for target = snippet
            with gzip.open(config["path_snippets"], "rt") as f:
                for line in f:
                    snippet = json.loads(line)
                    self.snippets[snippet["id"]] = snippet

        # Reviews: For document-level retrieval and text lookup
        if "path_reviews" in config:
            self.reviews = pd.read_parquet(config["path_reviews"])
            # Set review_id as index for fast lookup
            if "review_id" in self.reviews:
                self.reviews = self.reviews.set_index("review_id")

    def search(
        self, query: np.ndarray, query_text: Optional[str] = "query"
    ) -> list[dict[str, str | float | list[str]]]:
        """Search the FAISS index for similar items.

        Args:
            query: Query embedding as numpy array
            query_text: Text representation of query for debugging/logging

        Returns:
            List of dictionaries with search results including IDs, scores,
            item IDs, and text content
        """
        # Ensure query is 1D vector
        assert len(query.shape) == 1
        # Reshape to 2D for FAISS (expects batch format)
        query = query.reshape(1, -1)

        # Perform similarity search using FAISS
        distances, indices = self.index.search(query, self.top_k)

        results = []
        # Format results based on retrieval target (document/sentence/snippet)
        if self.target == "document":
            # Document-level retrieval: return full review text
            for dist, idx in zip(distances[0], indices[0]):
                text_id = self.ids[idx]  # Get text unit ID from index position
                results.append(
                    {
                        "id": text_id,
                        "score": dist,  # Similarity score
                        "item_ids": self.id2iids[text_id],  # Items mentioned in this text
                        "text": self.reviews.loc[text_id]["text"],  # Full review text
                        "query": query_text,
                    }
                )
        elif self.target == "sentence":  # Sentence-level retrieval
            for dist, idx in zip(distances[0], indices[0]):
                sentence_id = self.ids[idx]
                results.append(
                    {
                        "id": sentence_id,
                        "score": dist,
                        "item_ids": self.id2iids[sentence_id],
                        "text": self.sentences[sentence_id]["text"],  # Individual sentence
                        "query": query_text,
                    }
                )
        elif self.target == "snippet":  # Snippet-level retrieval
            for dist, idx in zip(distances[0], indices[0]):
                snippet_id = self.ids[idx]
                results.append(
                    {
                        "id": snippet_id,
                        "score": dist,
                        "item_ids": self.id2iids[snippet_id],
                        # Extract proposition text from snippet
                        "text": self.snippets[snippet_id]["prop"]["Proposition"],
                        "query": query_text,
                    }
                )
        else:
            raise ValueError(f"Unsupported target: {self.target}")
        return results

    def get_num_candidates(self) -> int:
        """Return the number of item candidates in the index"""
        if self.target == "document":
            return len(self.iid2id)
        else:  # for target in {"sentence", "snippet"}
            return len(self.iid2ids)


class LlamaIndexRetriever:
    """LlamaIndex-based retrieval system for document search.

    This class uses LlamaIndex with FAISS vector store for retrieving
    relevant documents (reviews) based on text queries.
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the LlamaIndex retriever.

        Args:
            config: Configuration dictionary containing model names, paths,
                    and retrieval parameters
        """
        self.config = config
        # Number of top results to retrieve
        self.top_k = config.get("top_k", 100)

        # Load the embedding model for text encoding
        hf_text_encoder_model_name = config["hf_text_encoder_model_name"]
        print(f"Loading embed model {hf_text_encoder_model_name}")
        embed_model = HuggingFaceEmbedding(
            model_name=hf_text_encoder_model_name, cache_folder=".cache/"
        )

        # Load the pre-built FAISS vector store
        path_index = config["path_index"]
        print(f"Loading index from {path_index}...")
        start_time = time.time()
        vector_store = FaissVectorStore.from_persist_dir(path_index)

        # Configure LlamaIndex settings
        Settings.llm = MockLLM()  # No LLM needed for retrieval-only
        Settings.embed_model = embed_model
        # Split documents into chunks for better retrieval granularity
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)

        # Create storage context and load the index
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store, persist_dir=path_index
        )
        self.index = load_index_from_storage(storage_context=storage_context)

        # Create retriever with specified top-k
        self.retriever = self.index.as_retriever(similarity_top_k=self.top_k)
        print(f"Done. Elapsed time: {time.time() - start_time:.2f} sec")

        # Load ID mappings for result processing
        self.id2iids = {}  # Review ID -> Item IDs
        with open(config["path_id2iids"], "rb") as f:
            self.id2iids = pickle.load(f)
        self.iid2id = {}  # Item ID -> Review ID
        with open(config["path_iid2id"], "rb") as f:
            self.iid2id = pickle.load(f)

        # Load reviews for text lookup
        self.reviews = pd.read_parquet(config["path_reviews"])

    def search(self, query: str) -> list[dict[str, str | float | list[str]]]:
        """Search for documents using text query.

        Args:
            query: Text query string

        Returns:
            List of dictionaries with search results including review IDs,
            similarity scores, item IDs, and text content
        """
        # Use LlamaIndex retriever to find similar documents
        response_nodes = self.retriever.retrieve(query)  # get self.top_k results
        # Sort by similarity score (descending)
        response_nodes = sorted(response_nodes, key=lambda node: -node.score)  # type: ignore

        results = []
        for i, response_node in enumerate(response_nodes):
            similarity = response_node.score  # Similarity score
            review_id = response_node.metadata["review_id"]  # Extract review ID from metadata

            # Get associated item IDs
            item_ids = self.id2iids[review_id]
            # Ensure item_ids is always a list for consistency
            if not isinstance(item_ids, list):  # doc retrieval might return single ID
                item_ids = [item_ids]

            results.append(
                {
                    "id": review_id,
                    "score": similarity,
                    "item_ids": item_ids,
                    "text": self.reviews.loc[review_id]["text"],  # Full review text
                }
            )
        return results

    def get_num_candidates(self) -> int:
        """Return the number of item candidates in the index"""
        return len(self.iid2id)


class LLMRecommender:
    """LLM-based baseline recommender system.

    This class implements baseline recommendation approaches using retrieval
    and ranking with LLMs. It supports document-level, sentence-level, and
    snippet-level retrieval strategies.
    """

    def __init__(self, config: dict[str, Any]):
        """Initialize the LLM recommender.

        Args:
            config: Configuration dictionary containing model settings,
                    retrieval parameters, and file paths
        """
        self.config = config

        # Configure LLM for response generation
        assert "llm" in config
        llm_config = config["llm"]
        assert llm_config.get("type") in {"openai", "fireworks"}
        self.openai_model_name = llm_config["model_name"]  # Model for text generation
        self.system_message = llm_config["system_message"]  # System prompt
        self.response_prompt = llm_config["prompt"]  # User prompt template
        self.openai_params = llm_config.get("params", {})  # Additional model parameters
        self.openai_usage = {}  # Track API usage for cost monitoring

        # Check if this is conversation-only mode (no retrieval)
        self.conversation_only = config.get("conversation_only", False)
        if self.conversation_only:
            # Skip index and encoder setup for conversation-only mode
            return

        # Set up retrieval index (FAISS or LlamaIndex)
        assert "index" in config
        index_config = config["index"]
        if index_config["type"] == "faiss":
            self.index_type = "faiss"
            self.index = FaissIndexRetriever(index_config)
        elif index_config["type"] == "llama-index":
            self.index_type = "llama-index"
            self.index = LlamaIndexRetriever(index_config)
        else:
            raise ValueError(f"Unsupported index type: {index_config['type']}")

        # Set up text encoder for query embedding
        assert "encoder" in config
        encoder_config = config["encoder"]
        if encoder_config["type"] == "openai":
            self.encoder = OpenAITextEncoder(encoder_config["model_name"])
        elif encoder_config["type"] == "sentence-transformer":
            self.encoder = SentenceTransformerTextEncoder(
                encoder_config["model_name"], device_id=config.get("device_id", -1)
            )
        elif encoder_config["type"] == "none":
            # LlamaIndex handles encoding internally
            assert index_config["type"] == "llama-index"
            self.encoder = None
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_config['type']}")

        # Configure scoring method for ranking retrieved items
        scorer_config = config.get("scorer", {})
        self.scorer_type = scorer_config.get("type", "raw_counts")
        if self.scorer_type == "RRF":  # Reciprocal Rank Fusion
            self.rrf_k = scorer_config.get("k", 60)
        elif self.scorer_type == "normalized-cos-sim":
            pass  # maybe make min-max values adjustable

        self.start_new_session()  # initialize

    def start_new_session(self):
        """Reset the state and start a new session.

        Clears intent history and scored items to begin fresh recommendation
        session for a new user.
        """
        self.intents = []
        self.scored_items = {}

    def respond(
        self, messages: list[dict[str, str]], retrieval_only: bool = False
    ) -> dict[str, Any]:
        """Generate a response to user messages by retrieving and ranking items.

        Args:
            messages: List of conversation messages with 'role' and 'content' keys
            retrieval_only: If True, return only retrieval results without ranking

        Returns:
            Dictionary containing response text and OpenAI usage statistics
        """
        # Extract the latest user message as the query
        user_message = messages[-1]["content"]

        # Handle conversation-only mode (no retrieval)
        if self.conversation_only:
            result = self.generate_response(messages)
            return result

        # Perform retrieval based on index type
        if isinstance(self.index, FaissIndexRetriever):
            # FAISS requires explicit encoding of query text
            assert self.encoder is not None
            user_message_emb = self.encoder(user_message, normalize=True)
            results = self.index.search(user_message_emb, query_text=user_message)
        else:
            # LlamaIndex handles encoding internally
            results = self.index.search(user_message)

        # Update item scores based on retrieval results
        # Assumption: results are sorted by relevance (most relevant first)
        evaluated_items = set()  # Track items to avoid double-counting
        for rank, result in enumerate(results):
            # Calculate weight based on ranking position
            weight = 1
            if self.scorer_type == "RRF":  # Reciprocal Rank Fusion
                weight = 1 / (self.rrf_k + rank)
            else:
                raise ValueError(f"Unsupported scorer type: {self.scorer_type}")

            # Process each item mentioned in this retrieved text
            assert isinstance(result["item_ids"], list)
            for item_id in result["item_ids"]:
                # Initialize item profile if not seen before
                if item_id not in self.scored_items:
                    self.scored_items[item_id] = ItemProfile(id=item_id)

                # Skip if we've already processed this item for this query
                if item_id in evaluated_items:
                    continue
                evaluated_items.add(item_id)

                # Initialize intent match tracking for this user message
                if user_message not in self.scored_items[item_id].intent_matches:
                    self.scored_items[item_id].intent_matches[user_message] = {
                        "positive_score": 0,
                        "negative_score": 0,
                    }

                # Add positive evidence (item was retrieved for this query)
                self.scored_items[item_id].intent_matches[user_message][
                    "positive_score"
                ] += weight

        # Return early if only retrieval results are needed
        if retrieval_only:
            return {
                "message": None,
                "scored_items": self.scored_items,
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }

        # Generate conversational response using LLM
        result = self.generate_response(messages)

        # Include scored items in the result for downstream processing
        result["scored_items"] = self.scored_items
        return result

    def generate_response(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Generate LLM response using conversation context.

        Args:
            messages: List of conversation messages

        Returns:
            Dictionary containing LLM response and usage statistics
        """
        # Prepare the prompt by filling in template parameters
        params = {}
        # Parse the prompt template to find required parameters
        for parsed_item in Formatter().parse(self.response_prompt):
            if parsed_item[1] is None:  # no key (literal text)
                continue
            key = parsed_item[1]
            if key == "context":
                # Fill in conversation history
                params[key] = format_messages(messages)

        # Format the final prompt with parameters
        prompt = self.response_prompt.format(**params)

        # Prepare messages for OpenAI API call
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt},
        ]

        # Generate response using OpenAI API
        response = call_openai_api(
            messages, self.openai_model_name, **self.openai_params
        )

        # Track API usage for cost monitoring
        if response.model_name not in self.openai_usage:
            self.openai_usage[response.model_name] = {
                "num_input_tokens": 0,
                "num_output_tokens": 0,
            }
        # Accumulate token usage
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
        }

    def get_num_candidates(self) -> int:
        """Get the total number of item candidates available for recommendation.

        Returns:
            Number of candidate items in the index
        """
        return self.index.get_num_candidates()
