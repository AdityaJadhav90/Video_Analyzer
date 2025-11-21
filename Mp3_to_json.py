import os
import whisper
import json

audios = os.listdir('Audio')  # folder "Audio" inside current directory
model = whisper.load_model("large-v2")

os.makedirs("jsons", exist_ok=True)  # ensure jsons folder exists

for audio in audios:
    tutorial_name = audio.split('_')[0]
    file_name = audio.split('_')[1].replace(".mp3", "")  # remove .mp3 if present

    json_path = f"jsons/{tutorial_name}.{file_name}.json"

    # Skip if JSON already exists
    if os.path.exists(json_path):
        print(f"Skipping {audio}, JSON already exists.")
        continue

    # Use relative path to audio
    result = model.transcribe(
        audio=f"Audio/{audio}",
        task="translate",
        word_timestamps=False
    )

    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": tutorial_name,
            "title": file_name,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

    # Save JSON file
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=4)

    print(chunks)
