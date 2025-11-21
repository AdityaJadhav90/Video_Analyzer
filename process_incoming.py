import pandas as pd
import numpy as np
import requests
import joblib
from sklearn.metrics.pairwise import cosine_similarity

df = joblib.load('embeddings.joblib')

def seconds_to_time(seconds):
    """Convert seconds to MM:SS format"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}:{secs:02d}"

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


new_df = df.iloc[max_index].copy()
# Add formatted time columns for better readability
new_df['start_time'] = new_df['start'].apply(seconds_to_time)
new_df['end_time'] = new_df['end'].apply(seconds_to_time)

# print(new_df[['title', 'text', 'number']])

prompt = f"""
I am teaching about the Universe in my playlist. 
Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, and the text at that time:  


{new_df[["title", "number", "start", "end", "start_time", "end_time", "text"]].to_json(orient="records")}  
---------------------------------  
"{incoming}"  

The user asked this question related to the video chunks. 
You have to answer in a human way (don't mention the above format, it's just for you). 

IMPORTANT: When telling the user where to watch, you MUST:
1. Tell them the VIDEO NUMBER (e.g., "Video 2", "Video 4")
2. Tell them the VIDEO TITLE (the exact title from the data)
3. Tell them the TIMESTAMP in MM:SS format (use the start_time and end_time fields, not the raw seconds)
4. Format it clearly like: "You can watch this in Video [number]: '[title]' at [MM:SS]"

Example format: "You can watch this in Video 2: 'Who Created Nothing Our Universe Formed From' at 6:29" or "Check out Video 4: 'How Big is The Universe' starting at 0:35"

Explain where and how much content is taught in which video. Guide the user to go to that particular video with clear instructions on which video number, title, and timestamp to watch.

If the user asks an unrelated question, tell them that you can only answer questions related to the Universe playlist.
"""


with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)
with open("response.txt", "w") as f:
    f.write(response)