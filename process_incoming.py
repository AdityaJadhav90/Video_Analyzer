import pandas as pd
import numpy as np
import requests
import joblib
from sklearn.metrics.pairwise import cosine_similarity

df = joblib.load('embeddings.joblib')

def create_embedding(text_list):
    # Fixed: correct Ollama embeddings endpoint & payload key
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    print(f"Embedding response: {r.text}")  # Debug output

    embedding = r.json().get("embeddings", [])
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream":False
    })

    response = r.json()
    print(response)
    return response

incoming = input("ask a question: ")
query_embedding = create_embedding([incoming])[0]

similarities = cosine_similarity(np.vstack(df['embedding']), [query_embedding]).flatten()
# print(similarities)
top_results = 30
max_index = similarities.argsort()[::-1][0::top_results]
# print(max_index)


new_df = df.iloc[max_index]
# print(new_df[['title', 'text', 'number']])

prompt = f"""
I am teaching about the Universe in my playlist. 
Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, and the text at that time:  


{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}  
---------------------------------  
"{incoming}"  

The user asked this question related to the video chunks. 
You have to answer in a human way (don’t mention the above format, it’s just for you). 
Explain where and how much content is taught in which video (mention the video number, title, and the timestamp). 
Guide the user to go to that particular video.  

If the user asks an unrelated question, tell them that you can only answer questions related to the Universe playlist.
"""


with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)
with open("response.txt", "w") as f:
    f.write(response)