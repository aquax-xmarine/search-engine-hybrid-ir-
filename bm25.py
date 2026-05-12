
import json
from utils import build_text
from utils import load_docs
from collections import defaultdict
import math
import re

from utils import build_text, load_docs
from rank_bm25 import BM25Okapi

# NLTK tools
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download once 
# import nltk
# nltk.download('stopwords')
# nltk.download('wordnet')

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# Tokenization + Cleaning
def tokenize(text):
    tokens = re.findall(r"\w+", text.lower())

    cleaned_tokens = []
    for t in tokens:
        if t in stop_words:
            continue
        lemma = lemmatizer.lemmatize(t)
        cleaned_tokens.append(lemma)

    return cleaned_tokens

# Load documents
docs = load_docs("processed_50k.ndjson")

# Build BM25 corpus
from rank_bm25 import BM25Okapi

corpus = [tokenize(build_text(doc)) for doc in docs]

# Build BM25 index
bm25 = BM25Okapi(corpus, k1=1.2, b=0.75)

# print("BM25 index ready")


# # Test BM25 search
# queries = [
#     "briana scott birth date",
#     "Canadian long distance runner",
#     "runners like Kipchoge"
# ]

# for query in queries:
#     print("\n==============================")
#     print("QUERY:", query)

#     query_tokens = tokenize(query)
#     scores = bm25.get_scores(query_tokens)

#     top_n = sorted(
#         enumerate(scores),
#         key=lambda x: x[1],
#         reverse=True
#     )[:5]

#     for idx, score in top_n:
#         print(docs[idx]["title"], score)