import subprocess
import os

def convert_to_mp4(input_path: str, output_path: str):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"{input_path} not found")
    command = [
        "ffmpeg",
        "-i", input_path,
        "-c:v", "libx264",
        "-c:a", "aac",
        "-strict", "experimental",
        "-y",
        output_path
    ]
    subprocess.run(command, check=True)
    return output_path
