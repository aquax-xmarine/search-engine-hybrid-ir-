# Step 1: Load embedding model
from sentence_transformers import SentenceTransformer
from utils import build_text   
from utils import load_docs
import chromadb

# Config
DATA_FILE = "processed_50k.ndjson"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "wiki_people"

BATCH_SIZE = 500
EMBED_BATCH_SIZE = 64

# Load model
# print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# print("Model loaded successfully.\n")



# Load documents
# print("Loading documents...")

docs = load_docs(DATA_FILE)

# print(f"Loaded {len(docs)} documents.\n")


# Create/connect to ChromaDB
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# Resume support 
existing_count = collection.count()

# print(f"Existing vectors in database: {existing_count}")

start_index = existing_count

# if start_index >= len(docs):
#     print("All documents already indexed.\n")
# else:
#     print(f"Resuming from document {start_index}\n")


# Process documents in batches
for start in range(start_index, len(docs), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(docs))

    # print("=" * 60)
    # print(f"Processing documents {start} -> {end}")
    # print("=" * 60)

    # Get batch of documents

    batch_docs = docs[start:end]

    batch_texts = [
        build_text(doc)
        for doc in batch_docs
    ]

    # Generate embeddings for the batch
    # print("Generating embeddings...")

    batch_embeddings = model.encode(
        batch_texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True
    )


    # Store in ChromaDB
    # print("Storing in ChromaDB...")

    try:

        collection.add(
            ids=[
                str(i)
                for i in range(start, end)
            ],

            embeddings=batch_embeddings.tolist(),

            documents=batch_texts,

            metadatas=[
                {
                    "title": doc.get("title", "")
                }
                for doc in batch_docs
            ]
        )

        # print(f"Successfully inserted {end}/{len(docs)} documents.\n")

    except Exception as e:

        print("\nERROR while inserting batch.")
        print(e)
        print(f"Failed batch: {start} -> {end}\n")


# print("=" * 60)
# print("Vector DB ready")
# print("=" * 60)


#  Search Function
def search(query, top_k=5):

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


# Test Query
if __name__ == "__main__":

    query = "briana scott"

    print(f"\nSearching for: {query}\n")

    results = search(query)

    print("Top Results:\n")

    for i in range(len(results["ids"][0])):

        doc_id = results["ids"][0][i]
        text = results["documents"][0][i]
        distance = results["distances"][0][i]

        print(f"{i + 1}. ID: {doc_id}")
        print("Distance:", distance)
        print(text[:300])
        print("\n" + "-" * 50 + "\n")