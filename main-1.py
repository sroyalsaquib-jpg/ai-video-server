import os
import base64
import asyncio
import tempfile
from pathlib import Path

import imageio_ffmpeg
import edge_tts

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Script to Story TTS")

origins = [
    x.strip() for x in
    os.getenv("ALLOWED_ORIGINS", "").split(",")
    if x.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class VoiceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: str = "hi-IN-SwaraNeural"

ALLOWED_VOICES = {
    "hi-IN-SwaraNeural",
    "hi-IN-MadhurNeural"
}

@app.get("/")
async def home():
    return {"status": "online"}

@app.post("/generate")
async def generate_voice(request: VoiceRequest):
    if not request.text.strip():
        raise HTTPException(400, "Script is empty")

    if request.voice not in ALLOWED_VOICES:
        raise HTTPException(400, "Unsupported voice")

    try:
        communicate = edge_tts.Communicate(
            request.text,
            request.voice,
            boundary="WordBoundary"
        )

        audio = bytearray()
        words = []

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])

            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 10000
                duration = chunk["duration"] / 10000

                words.append({
                    "text": chunk["text"],
                    "startMs": start,
                    "endMs": start + duration
                })

        return {
            "success": True,
            "audioBase64": base64.b64encode(audio).decode(),
            "mimeType": "audio/mpeg",
            "words": words,
            "timingStatus": "provider_metadata"
        }

    except Exception:
        raise HTTPException(
            502,
            "Voice generation failed. Please retry."
        )


MAX_VIDEO_BYTES = 100 * 1024 * 1024

@app.post("/convert-video")
async def convert_video(file: UploadFile = File(...)):
    temp = tempfile.TemporaryDirectory()
    folder = Path(temp.name)
    source = folder / "input.webm"
    target = folder / "video.mp4"
    try:
        size = 0
        with source.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds 100 MB")
                out.write(chunk)
        if not size:
            raise HTTPException(400, "Video file is empty")
        process = await asyncio.create_subprocess_exec(
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(target),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
        )
        try:
            _, err = await asyncio.wait_for(process.communicate(), timeout=300)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            raise HTTPException(504, "Video conversion timed out")
        if process.returncode != 0:
            raise HTTPException(400, "FFmpeg could not convert the video: " +
                                err.decode(errors="replace")[-1000:])
        return FileResponse(target, media_type="video/mp4", filename="video.mp4",
                            background=BackgroundTask(temp.cleanup))
    except HTTPException:
        temp.cleanup()
        raise
    except Exception:
        temp.cleanup()
        raise HTTPException(500, "Server video conversion failed")
    finally:
        await file.close()
