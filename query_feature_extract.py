import math
import re
from collections import Counter
import bm25
from utils import load_docs, build_text
from bm25 import tokenize
from collections import defaultdict
import math

docs = load_docs("processed_50k.ndjson")

corpus = [tokenize(build_text(doc)) for doc in docs]

N = len(corpus)
df = defaultdict(int)

for doc in corpus:
    for term in set(doc):
        df[term] += 1



def tokenize(text):
    return re.findall(r"\w+", text.lower())

# MAX_IDF
def max_idf(query, df, N):
    tokens = tokenize(query)

    if not tokens:
        return 0.0

    def idf(term):
        df_t = df.get(term, 0)
        return math.log((N - df_t + 0.5) / (df_t + 0.5) + 1)

    return max(idf(t) for t in tokens)



# Query Entropy
def query_entropy(query):
    tokens = tokenize(query)

    if not tokens:
        return 0.0

    counts = Counter(tokens)
    total = len(tokens)

    entropy = 0.0
    for freq in counts.values():
        p = freq / total
        entropy -= p * math.log(p + 1e-12)

    return entropy




# Intent Classification
def classify_intent(query):
    q = query.lower()

    tokens = re.findall(r"\w+", q)

    relational_keywords = [
        "like", "similar", "compare", "vs", "versus", "and",
        "better than", "difference", "related to"
    ]

    if any(kw in q for kw in relational_keywords):
        return "Relational"

    factual_patterns = [
        r"\bborn\b",
        r"\bbirth\b",
        r"\bage\b",
        r"\bheight\b",
        r"\bwho is\b",
        r"\bwhat is\b",
        r"\bwhen\b",
        r"\bwhere\b"
    ]

    if any(re.search(p, q) for p in factual_patterns):
        return "Factual"

    return "Descriptive"

# Convert intent to one-hot encoding
def encode_intent(intent):

    if intent == "Factual":
        return [1, 0, 0]

    elif intent == "Descriptive":
        return [0, 1, 0]

    elif intent == "Relational":
        return [0, 0, 1]

    return [0, 0, 0]


# Extract all features and combine into a single vector
def extract_query_features(query, df, N):

    # Feature 1: Max IDF
    f1 = max_idf(query, df, N)

    # Feature 2: Query entropy
    f2 = query_entropy(query)

    # Feature 3: Intent
    intent = classify_intent(query)

    # One-hot encode intent
    intent_vector = encode_intent(intent)

    # Final 5D feature vector
    x_query = [f1, f2] + intent_vector

    return x_query




# Alpha Prediction Function
def predict_alpha(x_query):

    # Unpack features
    max_idf_value = x_query[0]
    entropy_value = x_query[1]

    factual = x_query[2]
    descriptive = x_query[3]
    relational = x_query[4]

    # Base alpha
    alpha = 0.5

    # High IDF -> BM25 stronger
    if max_idf_value > 8:
        alpha += 0.3

    elif max_idf_value > 5:
        alpha += 0.1

    # High entropy -> Dense stronger
    if entropy_value > 1.5:
        alpha -= 0.2

    # Intent adjustments
    if factual:
        alpha += 0.2

    if descriptive:
        alpha -= 0.1

    if relational:
        alpha -= 0.4

    # Clamp to [0,1]
    alpha = max(0.0, min(1.0, alpha))

    return alpha



# Test Cases
if __name__ == "__main__":

    print("\nALPHA PREDICTION TESTS")

    queries = [
        "Briana Scott birth date",
        "Canadian long distance runner",
        "runners like Kipchoge"
    ]

    for q in queries:

        x_query = extract_query_features(q, df, N)
        alpha = predict_alpha(x_query)

        print("\nQuery:", q)
        print("Feature Vector:", x_query)
        print("Predicted Alpha:", alpha)