# Semantic Search System

This project implements a lightweight **semantic search system** using the **20 Newsgroups dataset**.
It uses vector embeddings, fuzzy clustering, and a semantic caching mechanism to efficiently retrieve semantically similar documents.

## Features

* SentenceTransformer embeddings for semantic representation
* FAISS vector database for fast similarity search
* Fuzzy clustering of documents
* Semantic cache to avoid recomputation of similar queries
* FastAPI service exposing the search API

## Project Structure

semantic-search-system
│
├── main.py
├── requirements.txt
├── README.md
│
└── models
  ├── embeddings.npy
  ├── cluster_centers.npy
  ├── dominant_clusters.npy
  └── vector_index.faiss

## Installation

Install the required dependencies:

```
pip install -r requirements.txt
```

## Run the API

Start the FastAPI server:

```
uvicorn main:app --reload
```

The server will start at:

```
http://127.0.0.1:8000
```

## Test the API

Open the interactive API documentation in your browser:

```
http://127.0.0.1:8000/docs
```

This page allows you to test the endpoints directly.

## API Endpoints

**POST /query**

Runs a semantic search query.

Example request:

```
{
  "query": "space shuttle launch"
}
```

Response contains:

* cache_hit
* matched_query
* similarity_score
* result
* dominant_cluster

**GET /cache/stats**

Returns statistics about the semantic cache including hit rate and number of entries.

**DELETE /cache**

Clears the semantic cache and resets cache statistics.

## Technologies Used

* Python
* FastAPI
* Sentence Transformers
* FAISS
* NumPy
* Scikit-learn
