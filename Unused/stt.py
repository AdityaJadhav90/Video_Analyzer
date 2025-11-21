import os
import whisper
import json

audios = os.listdir(r"E:\Project chat bot\Audio")
model = whisper.load_model("large-v2")

for audio in audios:
    tutorial_name = audio.split('_')[0]
    file_name = audio.split('_')[1].replace(".mp3", "")  # remove .mp3 if present

    # Use the current audio file
    result = model.transcribe(
        audio=rf"E:\Project chat bot\Audio\{audio}",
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

    # Save JSON file using tutorial number
    os.makedirs(r"E:\Project chat bot\jsons", exist_ok=True)
    with open(rf"E:\Project chat bot\jsons\{tutorial_name}.json", "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=4)

    print(chunks)
