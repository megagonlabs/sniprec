"""Create a Llama index from a parquet file containing reviews (for baseline)."""

from pathlib import Path
import json

# conda install -c pytorch faiss-cpu=1.8.0
# (there is a gpu version, but considering the size of our dataset and the complexity of setting up a search index on a GPU, CPU is fine)
# pip install llama-index-embeddings-huggingface
# pip install llama-index-vector-stores-faiss
# pip install fire
from llama_index.core import Document
from llama_index.core import Settings
from llama_index.core import StorageContext
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from tqdm import tqdm
import faiss
import fire
import pandas as pd


def load_data(path_reviews: str):
    reviews = pd.read_parquet(path_reviews)
    documents = []
    item_field = ""
    if "business_id" in reviews.columns:  # Yelp
        item_field = "business_id"
    elif "item_id" in reviews.columns:  # Amazon
        item_field = "item_id"
    else:
        raise
    if "review_id" in reviews.columns:
        reviews.reset_index(inplace=True)
    KEYS = ["review_id", item_field, "user_id"]

    num_empty = 0
    for review_id, review in tqdm(
        reviews.iterrows(), desc=f"Loading reviews from {path_reviews}"
    ):
        if len(review["text"].strip()) == 0:
            num_empty += 1
            continue

        metadata = {
            "review_id": review_id,
            item_field: review[item_field],
            "user_id": review["user_id"],
        }
        documents.append(
            Document(
                text=review["text"],
                metadata=metadata,
                excluded_embed_metadata_keys=KEYS,
                excluded_llm_metadata_keys=KEYS,
            )
        )
    print(f"Skipped {num_empty} empty reviews.")
    return documents


def run(
    path_reviews: Path,
    persist_dir: Path,
    embed_model: str = "BAAI/bge-base-en-v1.5",
    chunk_size: int = 512,
    chunk_overlap: int = 20,
    batch_size: int = 256,
):
    documents = load_data(path_reviews)

    embed_model = HuggingFaceEmbedding(
        model_name=embed_model, embed_batch_size=batch_size, cache_folder=".cache/"
    )
    d = embed_model._model.get_sentence_embedding_dimension()

    faiss_index = faiss.IndexFlatL2(d)

    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    Settings.llm = None
    Settings.embed_model = embed_model
    Settings.node_parser = SentenceSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    index.storage_context.persist(persist_dir=persist_dir)


if __name__ == "__main__":
    fire.Fire(run)
