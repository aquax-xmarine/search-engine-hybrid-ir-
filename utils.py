
import json

# Load documents
def load_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
    
    
# Build text field
def build_text(doc):
    infobox = doc.get("infobox", {}) or {}

    return " ".join([
        doc.get("title") or "",
        doc.get("abstract") or "",
        " ".join(str(v) for v in infobox.values() if v),
        doc.get("article_text") or ""
    ])