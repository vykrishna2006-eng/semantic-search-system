from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import faiss
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

app = FastAPI()

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load saved outputs from Colab
embeddings = np.load("models/embeddings.npy")
cntr = np.load("models/cluster_centers.npy")
dominant_clusters = np.load("models/dominant_clusters.npy")

index = faiss.read_index("models/vector_index.faiss")

n_clusters = cntr.shape[0]

# Placeholder documents
documents = ["Replace this with dataset documents"]

# -----------------------------
# Semantic Cache
# -----------------------------

semantic_cache = {
    i: {"queries": [], "embeddings": [], "results": []}
    for i in range(n_clusters)
}

cache_stats = {
    "hit_count": 0,
    "miss_count": 0
}

SIMILARITY_THRESHOLD = 0.85


class QueryRequest(BaseModel):
    query: str


def get_query_cluster(query_embedding):

    similarities = cosine_similarity(query_embedding, cntr)

    return int(np.argmax(similarities))


def check_cache(query_embedding):

    cluster_id = get_query_cluster(query_embedding)

    cluster_cache = semantic_cache[cluster_id]

    for i, emb in enumerate(cluster_cache["embeddings"]):

        sim = cosine_similarity(query_embedding, [emb])[0][0]

        if sim > SIMILARITY_THRESHOLD:

            cache_stats["hit_count"] += 1

            return True, cluster_id, sim, cluster_cache["queries"][i], cluster_cache["results"][i]

    cache_stats["miss_count"] += 1

    return False, cluster_id, None, None, None


def store_cache(query, query_embedding, result, cluster_id):

    semantic_cache[cluster_id]["queries"].append(query)
    semantic_cache[cluster_id]["embeddings"].append(query_embedding[0])
    semantic_cache[cluster_id]["results"].append(result)


@app.post("/query")

def query_api(request: QueryRequest):

    query = request.query

    query_embedding = model.encode([query])

    hit, cluster_id, sim, matched_query, result = check_cache(query_embedding)

    if hit:

        return {
            "query": query,
            "cache_hit": True,
            "matched_query": matched_query,
            "similarity_score": float(sim),
            "result": result,
            "dominant_cluster": cluster_id
        }

    distances, indices = index.search(query_embedding, 5)

    results = ["Example result"]

    store_cache(query, query_embedding, results, cluster_id)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": results,
        "dominant_cluster": cluster_id
    }


@app.get("/cache/stats")

def cache_stats_api():

    total_entries = sum(len(semantic_cache[c]["queries"]) for c in semantic_cache)

    total = cache_stats["hit_count"] + cache_stats["miss_count"]

    hit_rate = cache_stats["hit_count"] / total if total > 0 else 0

    return {
        "total_entries": total_entries,
        "hit_count": cache_stats["hit_count"],
        "miss_count": cache_stats["miss_count"],
        "hit_rate": hit_rate
    }


@app.delete("/cache")

def clear_cache():

    global semantic_cache

    semantic_cache = {
        i: {"queries": [], "embeddings": [], "results": []}
        for i in range(n_clusters)
    }

    cache_stats["hit_count"] = 0
    cache_stats["miss_count"] = 0

    return {"message": "Cache cleared successfully"}