import os
import re
import uuid
import base64
import subprocess
import urllib.request
import json
from pathlib import Path

from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, FileResponse
from faster_whisper import WhisperModel
import edge_tts

BASE_DIR = Path("runs")
BASE_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
YTDLP_COOKIES_B64 = os.environ.get("YTDLP_COOKIES_B64", "")
YTDLP_PROXY = os.environ.get("YTDLP_PROXY", "")

app = FastAPI(title="YT URL Dubbing")
whisper_model = None

YT_REGEX = re.compile(r"^https?://(www\.)?(youtube\.com/(watch\?v=|shorts/)|youtu\.be/)[\w\-]+")

def get_whisper():
    global whisper_model
    if whisper_model is None:
        whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return whisper_model

def run_cmd(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1200:] or "Komut başarısız")

def write_cookies_file(job_dir: Path):
    if not YTDLP_COOKIES_B64:
        return None
    cookie_path = job_dir / "cookies.txt"
    cookie_path.write_bytes(base64.b64decode(YTDLP_COOKIES_B64))
    return cookie_path

def download_yt(url: str, job_dir: Path) -> Path:
    out_tmpl = str(job_dir / "source.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", out_tmpl,
    ]
    cookie_path = write_cookies_file(job_dir)
    if cookie_path:
        cmd += ["--cookies", str(cookie_path)]
    if YTDLP_PROXY:
        cmd += ["--proxy", YTDLP_PROXY]
    cmd.append(url)
    run_cmd(cmd)

    mp4s = list(job_dir.glob("source*.mp4"))
    if not mp4s:
        raise RuntimeError("MP4 birleştirilemedi.")
    return mp4s[0]

def translate_text(text: str, target_lang: str) -> str:
    if not text.strip() or not GEMINI_API_KEY:
        return text
    payload = {
        "contents": [{
            "parts": [{
                "text": f"Translate naturally to '{target_lang}' for dubbing. Return only the translation.\n\n{text}"
            }]
        }]
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return text

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
      <body style="font-family:sans-serif;max-width:520px;margin:40px auto;">
        <h2>YouTube URL Dublaj</h2>
        <form action="/dub-url" method="post">
          <p><input type="url" name="url" placeholder="https://www.youtube.com/watch?v=..." style="width:100%" required></p>
          <p>Hedef Dil: <input type="text" name="target_lang" value="tr"></p>
          <p>Ses: <input type="text" name="voice" value="tr-TR-AhmetNeural"></p>
          <button type="submit">İndir, Dublajla ve İndir</button>
        </form>
      </body>
    </html>
    """

@app.post("/dub-url")
async def dub_url(
    url: str = Form(...),
    target_lang: str = Form("tr"),
    voice: str = Form("tr-TR-AhmetNeural"),
):
    if not YT_REGEX.match(url.strip()):
        return HTMLResponse("Geçerli bir YouTube URL gir.", status_code=400)

    job_id = str(uuid.uuid4())[:8]
    job_dir = BASE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    src_mp4 = download_yt(url.strip(), job_dir)

    orig_wav = job_dir / "orig.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(src_mp4), "-vn", "-ac", "1", "-ar", "16000", str(orig_wav)])

    model = get_whisper()
    segments, _ = model.transcribe(str(orig_wav), vad_filter=True)
    transcript = " ".join(s.text.strip() for s in segments if s.text.strip())

    translated = translate_text(transcript, target_lang)

    dub_mp3 = job_dir / "dub.mp3"
    await edge_tts.Communicate(text=translated, voice=voice).save(str(dub_mp3))

    out_mp4 = job_dir / "dubbed.mp4"
    run_cmd([
        "ffmpeg", "-y", "-i", str(src_mp4), "-i", str(dub_mp3),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)
    ])
    return FileResponse(path=out_mp4, filename=f"dubbed_{job_id}.mp4", media_type="video/mp4")
