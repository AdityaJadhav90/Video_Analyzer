import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    # Fixed: correct Ollama embeddings endpoint & payload key
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    print(f"Embedding response: {r.text}")  # Debug output

    embedding = r.json().get("embeddings", [])
    return embedding


jsons = os.listdir("jsons")  # List all the json files
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    print(f"Creating embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i] if i < len(embeddings) else []
        chunk_id += 1
        my_dicts.append(chunk)
        

df = pd.DataFrame.from_records(my_dicts)

joblib.dump(df, 'embeddings.joblib')  

