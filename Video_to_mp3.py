import os
import subprocess

files = os.listdir('Videos')
print(files)

for file in files:
    tutorial_name = file.split('.')[0]
    file_name = file.split('.')[1]
    output_path = f"Audio/{tutorial_name}_{file_name}.mp3"

    if os.path.exists(output_path):
        print(f"Skipping {output_path}, already exists.")
        continue

    print(tutorial_name, file_name)
    subprocess.run(['ffmpeg', '-i', f"Videos/{file}", output_path])
