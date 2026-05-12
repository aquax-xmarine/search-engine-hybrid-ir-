import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("wiki_people")

print("Total vectors:", collection.count())

print("\nSample records:\n")

data = collection.peek(limit=3)

for i in range(len(data["ids"])):

    print("ID:", data["ids"][i])

    print("Metadata:", data["metadatas"][i])

    print("Document:", data["documents"][i][:300])

    print("-" * 60)


print(collection.metadata)