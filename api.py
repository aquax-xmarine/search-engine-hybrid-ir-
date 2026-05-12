# from fastapi import FastAPI
# from pydantic import BaseModel
# from fastapi.middleware.cors import CORSMiddleware

# from query_feature_extract import extract_query_features, predict_alpha, df, N
# from vector_embeddings import model, collection
# from bm25 import bm25
# from fusion_retrieval import hybrid_search  # or paste the function here

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"]
# )


# class SearchReq(BaseModel):
#     query: str
#     top_k: int = 5


# @app.post("/search")
# def search(req: SearchReq):
#     x = extract_query_features(req.query, df, N)
#     alpha = predict_alpha(x)
#     results = hybrid_search(req.query, bm25, collection,
#                             model, alpha, req.top_k)

#     # Get metadata from ChromaDB using doc_ids
#     doc_ids = list(dict.fromkeys([str(doc_id) for doc_id, _ in results]))
#     chroma_results = collection.get(ids=doc_ids, include=["metadatas"])


#     meta_map = {
#         id_: meta.get("title", "")
#         for id_, meta in zip(
#             chroma_results["ids"],
#             chroma_results["metadatas"]
#         )
#     }

#     return [
#         {
#             "doc_id": doc_id,
#             "title": meta_map.get(str(doc_id), "Unknown"),
#             "score": round(score, 4),
#             "alpha": round(alpha, 2)
#         }
#         for doc_id, score in results
#     ]
