from fusion_retrieval import min_max_normalize, distance_to_similarity

# Hybrid search function


def hybrid_search(query, bm25, collection, model, alpha, top_k=5):

    # 1. BM25 retrieval
    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_top = sorted(
        enumerate(bm25_scores),
        key=lambda x: x[1],
        reverse=True
    )[:top_k * 5]   # retrieve more candidates

    bm25_ids = [i for i, _ in bm25_top]
    bm25_vals = [s for _, s in bm25_top]

    # 2. Dense retrieval
    query_embedding = model.encode(query).tolist()

    dense_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k * 5
    )

    dense_ids = dense_results["ids"][0]
    dense_distances = dense_results["distances"][0]

    dense_similarity = distance_to_similarity(dense_distances)

    # 3. Normalize scores
    bm25_norm = min_max_normalize(bm25_vals)
    dense_norm = min_max_normalize(dense_similarity)

    # 4. Merge candidate sets
    scores = {}

    # 4. Merge candidate sets WITH CONTRIBUTION TRACKING

    # BM25 contribution
    for idx, doc_id in enumerate(bm25_ids):
        doc_id = int(doc_id)
        bm25_score = alpha * bm25_norm[idx]

        if doc_id not in scores:
            scores[doc_id] = {"final": 0, "bm25": 0, "dense": 0}

        scores[doc_id]["final"] += bm25_score
        scores[doc_id]["bm25"] += bm25_score

    # Dense contribution
    for idx, doc_id in enumerate(dense_ids):
        doc_id = int(doc_id)
        dense_score = (1 - alpha) * dense_norm[idx]

        if doc_id not in scores:
            scores[doc_id] = {"final": 0, "bm25": 0, "dense": 0}

        scores[doc_id]["final"] += dense_score
        scores[doc_id]["dense"] += dense_score

    # 5. Rank and return top-k WITH SOURCE LABEL

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1]["final"],
        reverse=True
    )

    results = []
    for doc_id, score_dict in ranked:
        bm25_score = score_dict["bm25"]
        dense_score = score_dict["dense"]

        total = bm25_score + dense_score + 1e-9  # avoid division by zero

        bm25_ratio = bm25_score / total
        dense_ratio = dense_score / total

        if bm25_ratio > 0.6:
            source = "BM25"
        elif dense_ratio > 0.6:
            source = "Dense"
        else:
            source = "BM25 + Dense"

        results.append({
            "doc_id": doc_id,
            "score": score_dict["final"],
            "source": source,
            "bm25_ratio": round(bm25_ratio, 3),
            "dense_ratio": round(dense_ratio, 3)
        })

    # remove duplicates + limit top_k
    seen = set()
    deduped = []

    for item in results:
        doc_id = item["doc_id"]

        if doc_id not in seen:
            seen.add(doc_id)
            deduped.append((
                doc_id,
                item["score"],
                item["source"],
                item["bm25_ratio"],
                item["dense_ratio"]
            ))

    return deduped[:top_k]
