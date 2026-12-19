import subprocess

def merge_audio(original_video, reframed_video, output_video):

    command = [
        "ffmpeg",
        "-y",
        "-i", original_video,
        "-i", reframed_video,
        "-map", "1:v:0",
        "-map", "0:a:0?",
        "-c:v", "copy",
        "-c:a", "copy",
        output_video
    ]

    subprocess.run(command, check=True)

    print("Audio merging completed successfully!")