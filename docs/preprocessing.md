# Data Preprocessing

This document describes the data preprocessing for SnipRec and baselines. The preprocessing pipeline involves four main stages: data filtering, user simulation preparation, snippet extraction, and baseline setup.

```mermaid
flowchart TD
    %% Stage 1: Data Filtering
    A1[Filter Items & Reviews] --> A2[Verbalize Categories]

    %% Stage 2: User Simulation Prep
    A1 --> A3[Extract Seed Users]
    A3 --> A4[Exclude Eval Users from Reviews]
    A1 --> A5[Generate Review Summaries]
    A5 --> A6[Anonymize Summaries]
    A3 --> A7[Anonymize Seed Reviews]
    A6 --> A8[User Simulator]
    A7 --> A8

    %% Stage 3: Snippet Extraction
    A1 --> A9[Extract Snippets]
    A9 --> A10[Download Batch Results]
    A10 --> A11[Postprocess Snippets]
    A2 --> A11
    A4 --> A11
    A11 --> A12[Create FAISS Index]
    A12 --> A13[SnipRec & Snippet-Based Baseline]

    %% Stage 4: Baselines
    A4 --> A14[Create Dummy Reviews]
    A2 --> A14
    A14 --> A15[Create LlamaIndex]
    A15 --> A16[Document-based Baseline]
    A14 --> A17[Sentencize Reviews]
    A17 --> A18[Create FAISS Index]
    A18 --> A19[Sentence-based Baseline]

    style A8 fill:#e1f5fe
    style A13 fill:#f3e5f5
    style A16 fill:#e8f5e8
    style A19 fill:#fff3e0
```

## Dataset Statistics

| Dataset           | All Reviews | (Amazon) Reviews (Verified Purchase & Helpful Votes > 0) | Filtered Reviews | Unique Items | Unique Users |
| ----------------- | ----------: | -------------------------------------------------------: | ---------------: | -----------: | -----------: |
| Yelp Philadelphia |   6,990,280 |                                                      n/a |          335,236 |        3,046 |      232,379 |
| Amazon Books      |  29,475,453 |                                                6,443,853 |          249,596 |       10,000 |      232,379 |
| Amazon Clothing   |         n/a |                                                5,178,581 |          442,295 |       10,000 |      417,501 |

Note: Amazon Clothing (2,573,785 items) is a subset of Amazon Clothing, Shoes, and Jewelry (7,218,481), including only those items categorized as "Clothing." For Amazon datasets, we sample 10k Items at random (random seed = 0).

## 1. Preprocessing for Data Filtering

### Filtering Items and Reviews

Filters raw review and item data to include only relevant items with a minimum number of reviews. For Amazon datasets, samples 10,000 items at random.

#### Yelp

Focuses on Philadelphia food businesses with at least 10 reviews per business.

```shell
python data_preprocessing/yelp/philadelphia/filter_businesses_and_reviews.py -r data/yelp/raw/yelp_academic_dataset_review.json -b data/yelp/raw/yelp_academic_dataset_business.json --cities Philadelphia@PA --min-reviews-per-business 10 --review-out data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz --item-out data/yelp_philadelphia/items.filtered-v1.jsonl.gz

# Convert to parquet for efficient querying
python data_preprocessing/review_jsonl2parquet.py -r data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz -o data/yelp_philadelphia/reviews.filtered-v1.parquet
```

#### Amazon Books

Extracts verified purchase reviews with helpful votes from Books category.

```shell
# Filter for verified purchases with helpful votes
python data_preprocessing/amazon/extract_helpful_reviews.py -i data/amazon_books/raw/Books.jsonl.gz -o data/amazon_books/raw/Books.verified.helpful.jsonl.gz

# Sample 10k items (random seed=0)
python data_preprocessing/amazon/sample_reviews.py -r data/amazon_books/raw/Books.verified.helpful.jsonl.gz -i data/amazon_books/raw/meta_Books.jsonl.gz -n 10000 -o data/amazon_books

python data_preprocessing/review_jsonl2parquet.py -r data/amazon_books/reviews.filtered-v1.jsonl.gz -o data/amazon_books/reviews.filtered-v1.parquet
```

#### Amazon Clothing

Extracts verified purchase reviews with helpful votes from Clothing category within Clothing, Shoes, and Jewelry.

```shell
# Filter for verified purchases with helpful votes
python data_preprocessing/amazon/extract_helpful_reviews.py -i data/amazon_clothing-shoes-and-jewelry/raw/Clothing_Shoes_and_Jewelry.jsonl.gz -o data/amazon_clothing-shoes-and-jewelry/raw/Clothing_Shoes_and_Jewelry.verified.helpful.jsonl.gz

# Sample 10k items from Clothing subcategory only
python data_preprocessing/amazon/sample_reviews.py -r data/amazon_clothing-shoes-and-jewelry/raw/Clothing_Shoes_and_Jewelry.verified.helpful.jsonl.gz -i data/amazon_clothing-shoes-and-jewelry/raw/meta_Clothing_Shoes_and_Jewelry.jsonl.gz -n 10000 -o data/amazon_clothing --main-category "AMAZON FASHION" --category "Clothing"

python data_preprocessing/review_jsonl2parquet.py -r data/amazon_clothing/reviews.filtered-v1.jsonl.gz -o data/amazon_clothing/reviews.filtered-v1.parquet
```

### Verbalizing Categories

Converts structured category information into natural language sentences using OpenAI API for integration into dummy reviews.

#### Yelp

Processes business categories and attributes (e.g., "bubble tea" → "This place serves bubble tea.").

```shell
python data_preprocessing/yelp/philadelphia/verbalize_categories.py -i data/yelp_philadelphia/items.filtered-v1.jsonl.gz -o data/yelp_philadelphia/items.filtered-v1.categories-v1.gpt-4o-mini.json -m gpt-4o-mini-2024-07-18
python data_preprocessing/yelp/philadelphia/verbalize_attributes.py -i data/yelp_philadelphia/items.filtered-v1.jsonl.gz -o data/yelp_philadelphia/items.filtered-v1.attributes-v1.gpt-4o-mini.json -m gpt-4o-mini-2024-07-18
```

#### Amazon Books

Processes product categories for books.

```shell
python data_preprocessing/amazon/books/verbalize_categories.py -i data/amazon_books/items.filtered-v1.jsonl.gz -o data/amazon_books/items.filtered-v1.categories-v1.gpt-4o-mini.json -m gpt-4o-mini-2024-07-18
```

#### Amazon Clothing

Processes product categories for clothing items.

```shell
python data_preprocessing/amazon/clothing/verbalize_categories.py -i data/amazon_clothing/items.filtered-v1.jsonl.gz -o data/amazon_clothing/items.filtered-v1.categories-v1.gpt-4o-mini.json -m gpt-4o-mini-2024-07-18
```

## 2. Preprocessing for User Simulation

### Extract Seed Users for Evaluation

Selects evaluation seed data consisting of positive reviews (4-5 stars) from users with moderate review history (10-99 reviews). Outputs validation and test sets.

#### Yelp

Filters for food-related review categories to ensure evaluation focuses on culinary aspects.

```shell
mkdir -p data/yelp_philadelphia/split-v1

# Filter for useful positive reviews from users with 10-99 reviews
python data_preprocessing/yelp/philadelphia/extract_good_positive_reviews_for_eval.py -r data/yelp_philadelphia/reviews.filtered-v1.parquet -o data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.parquet

# Identify food-related reviews using OpenAI
python data_preprocessing/yelp/philadelphia/openai_batch_identify_key_category.v1.py -r data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.parquet -i data/yelp_philadelphia/items.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/yelp_philadelphia/review_category/gpt-4o-mini.review-categories
python data_preprocessing/yelp/philadelphia/openai_batch_identify_key_category.v1.download_file.py --batch-id `grep -e "batch_[^']*" -o data/yelp_philadelphia/review_category/gpt-4o-mini.review-categories.log` -o data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.category.gpt-4o-mini.v1.jsonl

# Sample 1000 evaluation seeds
python data_preprocessing/yelp/philadelphia/extract_eval_seed.py -r data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.parquet -i data/yelp_philadelphia/items.filtered-v1.jsonl.gz --review-category data/yelp_philadelphia/reviews.filtered-v1.u1r10-99.category.gpt-4o-mini.v1.jsonl -n 1000 -o data/yelp_philadelphia/split-v1
```

#### Amazon Books

```shell
mkdir -p data/amazon_books/split-v1
PYTHONPATH=. python data_preprocessing/amazon/extract_eval_seed.py -r data/amazon_books/reviews.filtered-v1.parquet -i data/amazon_books/items.filtered-v1.jsonl.gz --all-review data/amazon_books/raw/Books.jsonl.gz --item data/amazon_books/items.filtered-v1.jsonl.gz -n 1000 -o data/amazon_books/split-v1
```

#### Amazon Clothing

```shell
mkdir -p data/amazon_clothing/split-v1
PYTHONPATH=. python data_preprocessing/amazon/extract_eval_seed.py -r data/amazon_clothing/reviews.filtered-v1.parquet -i data/amazon_clothing/items.filtered-v1.jsonl.gz --all-review data/amazon_clothing-shoes-and-jewelry/raw/Clothing_Shoes_and_Jewelry.jsonl.gz --item data/amazon_clothing/items.filtered-v1.jsonl.gz -n 1000 -o data/amazon_clothing/split-v1
```

### Exclude Evaluation Users from Review Data

Excludes reviews written by evaluation users from the training review dataset to prevent data leakage during experiments.

#### Yelp

```shell
python data_preprocessing/remove_evalusers_from_reviews.py -r data/yelp_philadelphia/reviews.filtered-v1.parquet -e data/yelp_philadelphia/split-v1/eval.jsonl -o data/yelp_philadelphia/split-v1/reviews.parquet
```

#### Amazon Books

```shell
python data_preprocessing/remove_evalusers_from_reviews.py -r data/amazon_books/reviews.filtered-v1.parquet -e data/amazon_books/split-v1/eval.jsonl -o data/amazon_books/split-v1/reviews.parquet
```

#### Amazon Clothing

```shell
python data_preprocessing/remove_evalusers_from_reviews.py -r data/amazon_clothing/reviews.filtered-v1.parquet -e data/amazon_clothing/split-v1/eval.jsonl -o data/amazon_clothing/split-v1/reviews.parquet
```

### Generate Review Summaries

Generates summarized versions of reviews using OpenAI API to provide background context for user simulators.

#### Yelp

```shell
mkdir -p data/yelp_philadelphia/review_summaries

python data_preprocessing/yelp/philadelphia/openai_batch_summarize_reviews.py --reviews data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz --items data/yelp_philadelphia/items.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/yelp_philadelphia/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents -j 5 | tee data/yelp_philadelphia/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log
python data_preprocessing/yelp/philadelphia/openai_batch_summarize_reviews_download_file.py --batch-ids `grep -o -e "batch_[^']*" data/yelp_philadelphia/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log` -o data/yelp_philadelphia/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl
```

#### Amazon Books

```shell
mkdir -p data/amazon_books/review_summaries
python data_preprocessing/amazon/openai_batch_summarize_reviews.py --reviews data/amazon_books/reviews.filtered-v1.jsonl.gz --items data/amazon_books/items.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/amazon_books/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents -j 5 | tee data/amazon_books/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log
python data_preprocessing/amazon/openai_batch_summarize_reviews_download_file.py --batch-ids `grep -o -e "batch_[^']*" data/amazon_books/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log` -o data/amazon_books/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl
```

#### Amazon Clothing

```shell
mkdir -p data/amazon_clothing/review_summaries
python data_preprocessing/amazon/openai_batch_summarize_reviews.py --reviews data/amazon_clothing/reviews.filtered-v1.jsonl.gz --items data/amazon_clothing/items.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/amazon_clothing/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents -j 5 | tee data/amazon_clothing/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log
python data_preprocessing/amazon/openai_batch_summarize_reviews_download_file.py --batch-ids `grep -o -e "batch_[^']*" data/amazon_clothing/review_summaries/input.v1.gpt-4o-mini.summaries.5revs-5sents.log` -o data/amazon_clothing/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl
```

### Anonymize Reviews

Replaces business names, person names, and location names with generic terms (e.g., "the restaurant", "the server") using OpenAI API to protect privacy.

#### Yelp

```shell
python data_preprocessing/yelp/philadelphia/anonymize_reviews_in_seeds.py -i data/yelp_philadelphia/split-v1/val.jsonl -o data/yelp_philadelphia/split-v1/val.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/yelp/philadelphia/anonymize_reviews_in_seeds.py -i data/yelp_philadelphia/split-v1/eval.jsonl -o data/yelp_philadelphia/split-v1/eval.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/yelp/philadelphia/anonymize_review_summaries.py -i data/yelp_philadelphia/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl --items data/yelp_philadelphia/items.filtered-v1.jsonl.gz -o data/yelp_philadelphia/gpt-4o-mini.summaries.5revs-5sents.v1.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
```

#### Amazon Books

```shell
python data_preprocessing/amazon/books/anonymize_reviews_in_seeds.py -i data/amazon_books/split-v1/val.jsonl -o data/amazon_books/split-v1/val.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/amazon/books/anonymize_reviews_in_seeds.py -i data/amazon_books/split-v1/eval.jsonl -o data/amazon_books/split-v1/eval.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/amazon/books/anonymize_review_summaries.py -i data/amazon_books/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl --items data/amazon_books/items.filtered-v1.jsonl.gz -o data/amazon_books/gpt-4o-mini.summaries.5revs-5sents.v1.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
```

#### Amazon Clothing

```shell
python data_preprocessing/amazon/clothing/anonymize_reviews_in_seeds.py -i data/amazon_clothing/split-v1/val.jsonl -o data/amazon_clothing/split-v1/val.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/amazon/clothing/anonymize_reviews_in_seeds.py -i data/amazon_clothing/split-v1/eval.jsonl -o data/amazon_clothing/split-v1/eval.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
python data_preprocessing/amazon/clothing/anonymize_review_summaries.py -i data/amazon_clothing/review_summaries/gpt-4o-mini.summaries.5revs-5sents.v1.jsonl --items data/amazon_clothing/items.filtered-v1.jsonl.gz -o data/amazon_clothing/gpt-4o-mini.summaries.5revs-5sents.v1.anonymized.gpt-4o-mini.jsonl --openai-model-name gpt-4o-mini-2024-07-18
```


## 3. Preprocessing for Snippet Extraction

### Extract Snippets from Reviews

Extracts atomic propositions (snippets) from review text using OpenAI's batch processing API. Each snippet represents a single fact or opinion from the review.

#### Yelp

```bash
mkdir -p data/yelp_philadelphia/snippet_extraction

# Submit batch job to OpenAI
python snippet_extraction/yelp/philadelphia/openai_batch_snippet_extraction.v1.py --reviews data/yelp_philadelphia/reviews.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/yelp_philadelphia/snippet_extraction/input.v1.gpt-4o-mini -j 5 | tee data/yelp_philadelphia/snippet_extraction/input.v1.gpt-4o-mini.log

# Download results using batch ID from log
python snippet_extraction/yelp/openai_batch_snippet_extraction.v1.download_file.py --batch-id `grep -e "batch_[^']*" -o data/yelp_philadelphia/snippet_extraction/input.v1.gpt-4o-mini.log` --reviews data/yelp_philadelphia/reviews.filtered-v1.parquet -o data/yelp_philadelphia/snippets.gpt-4o-mini.v1.jsonl.gz

# Postprocess and filter snippets
python snippet_extraction/yelp/postprocess_snippet_v1.py --snippets data/yelp_philadelphia/snippets.gpt-4o-mini.v1.jsonl.gz --reviews data/yelp_philadelphia/split-v1/reviews.parquet --item data/yelp_philadelphia/items.filtered-v1.jsonl.gz -c data/yelp_philadelphia/items.filtered-v1.categories-v1.gpt-4o-mini.json -a data/yelp_philadelphia/items.filtered-v1.attributes-v1.gpt-4o-mini.json -o data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz
```

#### Amazon Books

```shell
mkdir data/amazon_books/snippet_extraction

# Submit batch job
python snippet_extraction/amazon/books/openai_batch_snippet_extraction.v1.py --reviews data/amazon_books/reviews.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/amazon_books/snippet_extraction/input.v1.gpt-4o-mini -j 5 | tee data/amazon_books/snippet_extraction/input.v1.gpt-4o-mini.log

# Download results
python snippet_extraction/amazon/openai_batch_snippet_extraction.v1.download_file.py --batch-id `grep -e "batch_[^']*" -o data/amazon_books/snippet_extraction/input.v1.gpt-4o-mini.log` --reviews data/amazon_books/reviews.filtered-v1.parquet -o data/amazon_books/snippets.gpt-4o-mini.v1.jsonl.gz

# Postprocess
python snippet_extraction/amazon/postprocess_snippet_v1.py --snippets data/amazon_books/snippets.gpt-4o-mini.v1.jsonl.gz --reviews data/amazon_books/split-v1/reviews.parquet --item data/amazon_books/items.filtered-v1.jsonl.gz -c data/amazon_books/items.filtered-v1.categories-v1.gpt-4o-mini.json -o data/amazon_books/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz
```

#### Amazon Clothing

```shell
mkdir data/amazon_clothing/snippet_extraction

# Submit batch job
python snippet_extraction/amazon/clothing/openai_batch_snippet_extraction.v1.py --reviews data/amazon_clothing/reviews.filtered-v1.jsonl.gz -m gpt-4o-mini-2024-07-18 -o data/amazon_clothing/snippet_extraction/input.v1.gpt-4o-mini -j 5 | tee data/amazon_clothing/snippet_extraction/input.v1.gpt-4o-mini.log

# Download results
python snippet_extraction/amazon/openai_batch_snippet_extraction.v1.download_file.py --batch-id `grep -e "batch_[^']*" -o data/amazon_clothing/snippet_extraction/input.v1.gpt-4o-mini.log` --reviews data/amazon_clothing/reviews.filtered-v1.parquet -o data/amazon_clothing/snippets.gpt-4o-mini.v1.jsonl.gz

# Postprocess
python snippet_extraction/amazon/postprocess_snippet_v1.py --snippets data/amazon_clothing/snippets.gpt-4o-mini.v1.jsonl.gz --reviews data/amazon_clothing/split-v1/reviews.parquet --item data/amazon_clothing/items.filtered-v1.jsonl.gz -c data/amazon_clothing/items.filtered-v1.categories-v1.gpt-4o-mini.json -o data/amazon_clothing/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz
```

### Create Vector Index of Snippets

Creates a FAISS vector index from snippet data using BGE embeddings for efficient similarity search during retrieval.

#### Yelp

```shell
python data_preprocessing/create_faiss_index_from_snippet_jsonl.py -i data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/yelp_philadelphia/split-v1/snippets.gpt-4o-mini.v1.faiss
```

#### Amazon Books

```shell
python data_preprocessing/create_faiss_index_from_snippet_jsonl.py -i data/amazon_books/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/amazon_books/split-v1/snippets.gpt-4o-mini.v1.faiss
```

#### Amazon Clothing

```shell
python data_preprocessing/create_faiss_index_from_snippet_jsonl.py -i data/amazon_clothing/split-v1/snippets.gpt-4o-mini.v1.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/amazon_clothing/split-v1/snippets.gpt-4o-mini.v1.faiss
```


## 4. Preprocessing for Baselines

### Create Dummy Reviews from Item Information

Creates synthetic reviews for each item containing verbalized category information to augment the review dataset with objective item attributes.

#### Yelp

Includes both categories and attributes.

```shell
python data_preprocessing/yelp/philadelphia/add_item_info_to_reviews.py -r data/yelp_philadelphia/split-v1/reviews.parquet --items data/yelp_philadelphia/items.filtered-v1.jsonl.gz -c data/yelp_philadelphia/items.filtered-v1.categories-v1.gpt-4o-mini.json -a data/yelp_philadelphia/items.filtered-v1.attributes-v1.gpt-4o-mini.json -o data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.parquet
python data_preprocessing/extract_rid2iid.py -i data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.parquet --output-rid2iid data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.rid2iid.pkl --output-iid2rid data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.iid2rid.pkl
```

#### Amazon Books

Includes categories only.

```shell
python data_preprocessing/amazon/add_item_info_to_reviews.py -r data/amazon_books/split-v1/reviews.parquet --items data/amazon_books/items.filtered-v1.jsonl.gz -c data/amazon_books/items.filtered-v1.categories-v1.gpt-4o-mini.json -o data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.parquet
python data_preprocessing/extract_rid2iid.py -i data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.parquet --output-rid2iid data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.rid2iid.pkl --output-iid2rid data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.iid2rid.pkl
```

#### Amazon Clothing

Includes categories only.

```shell
python data_preprocessing/amazon/add_item_info_to_reviews.py -r data/amazon_clothing/split-v1/reviews.parquet --items data/amazon_clothing/items.filtered-v1.jsonl.gz -c data/amazon_clothing/items.filtered-v1.categories-v1.gpt-4o-mini.json -o data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.parquet
python data_preprocessing/extract_rid2iid.py -i data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.parquet --output-rid2iid data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.rid2iid.pkl --output-iid2rid data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.iid2rid.pkl
```


### Review Baseline

Builds a vector index from review documents using LlamaIndex and FAISS for document-level retrieval baseline. Reviews are chunked into 512-token segments with 20-token overlap.

#### Yelp

```shell
mkdir -p data/yelp_philadelphia/split-v1/llama-index
python data_preprocessing/create_llama_index_from_review_parquet.py data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.parquet --persist_dir data/yelp_philadelphia/split-v1/llama-index/doc.item-v1.gpt-4o-mini.bge-base --embed_model BAAI/bge-base-en-v1.5 --chunk_size 512 --chunk_overlap 20
```

#### Amazon Books

```shell
mkdir -p data/amazon_books/split-v1/llama-index
python data_preprocessing/create_llama_index_from_review_parquet.py data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.parquet --persist_dir data/amazon_books/split-v1/llama-index/doc.item-v1.gpt-4o-mini.bge-base --embed_model BAAI/bge-base-en-v1.5 --chunk_size 512 --chunk_overlap 20
```

#### Amazon Clothing

```shell
mkdir -p data/amazon_clothing/split-v1/llama-index
python data_preprocessing/create_llama_index_from_review_parquet.py data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.parquet --persist_dir data/amazon_clothing/split-v1/llama-index/doc.item-v1.gpt-4o-mini.bge-base --embed_model BAAI/bge-base-en-v1.5 --chunk_size 512 --chunk_overlap 20
```

### Sentence Baseline

Uses spaCy to segment review text into sentences and creates a FAISS vector index using BGE embeddings for sentence-level retrieval baseline.

#### Yelp

```shell
python data_preprocessing/sentencize_reviews.py -r data/yelp_philadelphia/split-v1/reviews.item-v1.gpt-4o-mini.parquet -o data/yelp_philadelphia/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz
python data_preprocessing/create_faiss_index_from_sentence_jsonl.py -i data/yelp_philadelphia/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/yelp_philadelphia/split-v1/sentences-v1.gpt-4o-mini.faiss
```

#### Amazon Books

```shell
python data_preprocessing/sentencize_reviews.py -r data/amazon_books/split-v1/reviews.item-v1.gpt-4o-mini.parquet -o data/amazon_books/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz
python data_preprocessing/create_faiss_index_from_sentence_jsonl.py -i data/amazon_books/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/amazon_books/split-v1/sentences-v1.gpt-4o-mini.faiss
```

#### Amazon Clothing

```shell
python data_preprocessing/sentencize_reviews.py -r data/amazon_clothing/split-v1/reviews.item-v1.gpt-4o-mini.parquet -o data/amazon_clothing/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz
python data_preprocessing/create_faiss_index_from_sentence_jsonl.py -i data/amazon_clothing/split-v1/sentences-v1.gpt-4o-mini.jsonl.gz -m BAAI/bge-base-en-v1.5 -o data/amazon_clothing/split-v1/sentences-v1.gpt-4o-mini.faiss
```