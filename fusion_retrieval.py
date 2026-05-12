import numpy as np
from query_feature_extract import extract_query_features, predict_alpha, df, N
from vector_embeddings import model, collection
from bm25 import bm25

# Normalize function (BM25 / Dense)
def min_max_normalize(scores):

    min_s = min(scores)
    max_s = max(scores)

    if max_s == min_s:
        return [1.0 for _ in scores]

    return [
        (s - min_s) / (max_s - min_s)
        for s in scores
    ]



# Convert Chroma distances to similarities
def distance_to_similarity(distances):

    return [
        1 / (1 + d) for d in distances
    ]


# # Hybrid search function
# def hybrid_search(query, bm25, collection, model, alpha, top_k=5):

#     # 1. BM25 retrieval
#     query_tokens = query.lower().split()
#     bm25_scores = bm25.get_scores(query_tokens)

#     bm25_top = sorted(
#         enumerate(bm25_scores),
#         key=lambda x: x[1],
#         reverse=True
#     )[:top_k * 5]   # retrieve more candidates

#     bm25_ids = [i for i, _ in bm25_top]
#     bm25_vals = [s for _, s in bm25_top]


#     # 2. Dense retrieval
#     query_embedding = model.encode(query).tolist()

#     dense_results = collection.query(
#         query_embeddings=[query_embedding],
#         n_results=top_k * 5
#     )

#     dense_ids = dense_results["ids"][0]
#     dense_distances = dense_results["distances"][0]

#     dense_similarity = distance_to_similarity(dense_distances)


#     # 3. Normalize scores
#     bm25_norm = min_max_normalize(bm25_vals)
#     dense_norm = min_max_normalize(dense_similarity)

    
#     # 4. Merge candidate sets
#     scores = {}

#     # BM25 contribution
#     for idx, doc_id in enumerate(bm25_ids):
#         scores[doc_id] = scores.get(doc_id, 0) + alpha * bm25_norm[idx]

#     # Dense contribution
#     for idx, doc_id in enumerate(dense_ids):
#         scores[doc_id] = scores.get(doc_id, 0) + (1 - alpha) * dense_norm[idx]


#     # 5. Rank and return top-k
#     ranked = sorted(
#         scores.items(),
#         key=lambda x: x[1],
#         reverse=True
#     )[:top_k]


#     return ranked



# query = "briana scott birth date"

# x_query = extract_query_features(query, df, N)
# alpha = predict_alpha(x_query)

# results = hybrid_search(
#     query,
#     bm25,
#     collection,
#     model,
#     alpha
# )

# for doc_id, score in results:
#     print(doc_id, score)