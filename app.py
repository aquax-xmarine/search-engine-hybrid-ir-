print("importing query_feature_extract...")
from query_feature_extract import extract_query_features, predict_alpha, df, N
print("done")

print("importing vector_embeddings...")
from vector_embeddings import model, collection
print("done")

print("importing bm25...")
from bm25 import bm25, tokenize
print("done")

print("importing hybrid_search...")
from hybrid_search import hybrid_search
print("done")

from flask import Flask, request, jsonify, render_template
from utils import load_docs, build_text

import re

from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

app = Flask(__name__)

# Load docs once at startup
docs = load_docs("processed_50k.ndjson")


def make_wiki_url(title):
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Empty query"}), 400

    x_query = extract_query_features(query, df, N)
    alpha = predict_alpha(x_query)

    ranked = hybrid_search(query, bm25, collection, model, alpha, top_k=10)

    results = []

    for doc_id, score, source, bm25_ratio, dense_ratio in ranked:
        doc = docs[int(doc_id)]
        title = doc.get("title", "Unknown")
        doc_text = build_text(doc)
        snippet = extract_snippet(doc_text, query)

        results.append({
            "title": title,
            "abstract": snippet,
            "score": round(score, 4),
            "retrieval_source": source,
            "bm25_ratio": bm25_ratio,
            "dense_ratio": dense_ratio,
            "url": make_wiki_url(title)
        })
    return jsonify({"query": query, "alpha": round(alpha, 3), "results": results})



def extract_snippet(text, query, window=40):
    from bm25 import tokenize
    
    # Use both original words AND lemmatized for matching
    original_terms = [t.lower() for t in query.split() if len(t) > 2]
    lemmatized_terms = tokenize(query)
    query_terms = list(set(original_terms + lemmatized_terms))
    
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    snippets = []
    for sent in sentences:
        if any(term in sent.lower() for term in query_terms):
            highlighted = sent
            for term in original_terms + lemmatized_terms:  # highlight original words only
                highlighted = re.sub(
                    f"(?i)({re.escape(term)})",
                    r"<mark>\1</mark>",
                    highlighted
                )
            snippets.append(highlighted)
        if len(snippets) >= 2:
            break
    
    return " ... ".join(snippets) if snippets else text[:200]



print("starting flask...")
if __name__ == "__main__":
    app.run(debug=False)