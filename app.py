import os
import re
import uuid
import zipfile
import subprocess
import urllib.request
import json
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
import edge_tts

BASE_DIR = Path("runs")
BASE_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

app = FastAPI(title="Studio Dub & SRT")


def run_cmd(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-1200:] or "Komut başarısız")


def get_whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel("tiny", device="cpu", compute_type="int8")


def fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3_600_000
    ms %= 3_600_000
    m = ms // 60_000
    ms %= 60_000
    s = ms // 1000
    ms %= 1000
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def protect_terms(text: str, terms: list[str]):
    mapping = {}
    protected = text
    for i, term in enumerate(terms):
        if not term:
            continue
        token = f"TERM保护{i}X"
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        if pattern.search(protected):
            mapping[token] = term
            protected = pattern.sub(token, protected)
    return protected, mapping


def restore_terms(text: str, mapping: dict[str, str]) -> str:
    restored = text
    for token, original in mapping.items():
        restored = re.sub(re.escape(token), original, restored, flags=re.IGNORECASE)
    return restored


def translate_segments(segments_data: list[dict], target_lang: str, glossary_raw: str) -> list[dict]:
    terms = [t.strip() for t in re.split(r"[,\n]", glossary_raw) if t.strip()]
    if not GEMINI_API_KEY:
        return [
            {**seg, "translated": seg["text"]}
            for seg in segments_data
        ]

    prepared = []
    mappings = []
    for seg in segments_data:
        prot, mp = protect_terms(seg["text"], terms)
        mappings.append(mp)
        prepared.append({"id": seg["id"], "text": prot})

    prompt = (
        f"Translate each item naturally to '{target_lang}' for dubbing. "
        "Keep tokens like TERM保护0X untouched. "
        "Return ONLY a JSON array of objects with keys 'id' and 'translated'.\n\n"
        + json.dumps(prepared, ensure_ascii=False)
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            raw = json.loads(r.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"].strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
            parsed = {item["id"]: item["translated"] for item in json.loads(raw)}
    except Exception:
        parsed = {}

    out = []
    for idx, seg in enumerate(segments_data):
        tr = parsed.get(seg["id"], seg["text"])
        tr = restore_terms(tr, mappings[idx])
        out.append({**seg, "translated": tr})
    return out


def build_srt(items: list[dict]) -> str:
    lines = []
    for i, item in enumerate(items, start=1):
        lines.append(str(i))
        lines.append(f"{fmt_srt_time(item['start'])} --> {fmt_srt_time(item['end'])}")
        lines.append(item["translated"].strip() or item["text"].strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


@app.get("/health")
def health():
    return JSONResponse({"ok": True})


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
      <body style="font-family:sans-serif;max-width:560px;margin:40px auto;line-height:1.5;">
        <h2>Dublaj & SRT Stüdyo Paketi</h2>
        <form action="/process" method="post" enctype="multipart/form-data">
          <p><label>Video Dosyası (MP4/MOV):<br>
            <input type="file" name="video" accept="video/*" required></label></p>
          <p><label>Hedef Dil:<br>
            <input type="text" name="target_lang" value="tr" style="width:100%"></label></p>
          <p><label>Ses:<br>
            <input type="text" name="voice" value="tr-TR-AhmetNeural" style="width:100%"></label></p>
          <p><label>Çevrilmeyecek Terimler / Marka Adları (virgülle ayır):<br>
            <textarea name="glossary" rows="3" style="width:100%" placeholder="OpenAI, Render, FastAPI, Erzurum"></textarea></label></p>
          <button type="submit" style="padding:10px 18px;font-size:16px;">Paket Oluştur (ZIP)</button>
        </form>
      </body>
    </html>
    """


@app.post("/process")
async def process_video(
    video: UploadFile = File(...),
    target_lang: str = Form("tr"),
    voice: str = Form("tr-TR-AhmetNeural"),
    glossary: str = Form(""),
):
    job_id = str(uuid.uuid4())[:8]
    job_dir = BASE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(video.filename or "input.mp4").suffix or ".mp4"
    src_video = job_dir / f"source{ext}"
    src_video.write_bytes(await video.read())

    try:
        orig_wav = job_dir / "orig.wav"
        run_cmd(["ffmpeg", "-y", "-i", str(src_video), "-vn", "-ac", "1", "-ar", "16000", str(orig_wav)])

        model = get_whisper_model()
        segments, _ = model.transcribe(str(orig_wav), vad_filter=True)
        seg_list = [
            {"id": i, "start": float(s.start), "end": float(s.end), "text": s.text.strip()}
            for i, s in enumerate(segments)
            if s.text.strip()
        ]
        if not seg_list:
            return HTMLResponse("Ses içinde konuşma algılanamadı.", status_code=400)

        translated_segs = translate_segments(seg_list, target_lang.strip() or "tr", glossary)

        srt_path = job_dir / "subtitles.srt"
        srt_path.write_text(build_srt(translated_segs), encoding="utf-8")

        full_text = " ".join(item["translated"] for item in translated_segs)
        dub_mp3 = job_dir / "voiceover.mp3"
        await edge_tts.Communicate(text=full_text, voice=voice.strip() or "tr-TR-AhmetNeural").save(str(dub_mp3))

        out_mp4 = job_dir / "dubbed.mp4"
        run_cmd([
            "ffmpeg", "-y", "-i", str(src_video), "-i", str(dub_mp3),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)
        ])

        zip_path = job_dir / f"package_{job_id}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_mp4, arcname="dubbed.mp4")
            zf.write(srt_path, arcname="subtitles.srt")
            zf.write(dub_mp3, arcname="voiceover.mp3")

        return FileResponse(path=zip_path, filename=f"dub_package_{job_id}.zip", media_type="application/zip")
    except Exception as e:
        return HTMLResponse(f"Hata: {e}", status_code=500)
