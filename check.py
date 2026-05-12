from utils import load_docs 
docs = load_docs('processed_50k.ndjson') 
titles = [d['title'] for d in docs] 
matches = [t for t in titles if 'Einstein' in t] 
print(matches[:10]) 
