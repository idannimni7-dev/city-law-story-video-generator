"""AI-powered city-law story video generator (1080x1920, English).

Pipeline:
  1. Ask for a city's law (or reuse the one already in script.json).
  2. Load the 10-scene script from script.json (or let OpenRouter write one when it is missing).
  3. Ask for script approval (y/n) before spending money on images.
  4. Use the `ch` reference image to guide visual style and character consistency, then render one
     9:16 image per scene with it as a reference (images/).
  5. OpenRouter video models animate only the 2 key scenes (VIDEO_SCENES) into 4s clips (videos/);
     every other scene gets a smooth Ken Burns camera move.
  6. edge-tts creates one narration file per scene (audio/).
  7. MoviePy assembles animated clips + Ken Burns stills with a generated ambient music bed
     (bg_music.mp3, 12% volume) -> final_short.mp4 (no on-screen text).

Usage:
  python main.py                 # interactive
  python main.py --rule "..."    # provide the city's law and skip the prompt
  python main.py --mock          # offline-ish test: canned script + placeholder images (no OpenRouter calls)
  python main.py --rebuild-audio # re-do the narration + video from existing script/images/videos (no OpenRouter calls)
  python main.py --resume        # continue an interrupted run, skipping files that already exist
  python main.py --yes           # auto-approve the script (no y/n prompt)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import edge_tts
import numpy as np
import requests
from dotenv import load_dotenv
from moviepy import (
    AudioFileClip,
    CompositeAudioClip,
    VideoClip,
    VideoFileClip,
    concatenate_videoclips,
)
from moviepy import afx
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
VIDEOS_DIR = BASE_DIR / "videos"
AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = BASE_DIR / "final_short.mp4"
SCRIPT_FILE = BASE_DIR / "script.json"
MUSIC_FILE = BASE_DIR / "bg_music.mp3"

OPENROUTER_URL = "https://openrouter.ai/api/v1"
SCRIPT_MODEL = "deepseek/deepseek-v4.1-flash"
# First available model wins; the rest are fallbacks if a model is unavailable.
IMAGE_MODELS = [
    ("bytedance-seed/seedream-5.0-flash", {"resolution": "2K"}),
    ("bytedance-seed/seedream-5-5", {"resolution": "2K"}),
    ("black-forest-labs/flux.2-pro", {}),
]
VIDEO_MODEL = "bytedance/seedance-2.0-mini"
# 1-based scene numbers to animate: only 2 key scenes (opening + the sleep-talk reveal) to stay under $0.50.
VIDEO_SCENES = (1, 8)
VIDEO_SECONDS = 4
VIDEO_RETRIES = 3  # attempts per scene before falling back to the still image
VIDEO_RETRY_DELAY = 3  # seconds between attempts
VOICE = "en-US-BrianMultilingualNeural"
VOICE_RATE = "+15%"  # energetic but clear pacing
VOICE_PITCH = "+0Hz"
TRIM_SILENCE = True  # cut leading/trailing silence so scenes join with no dead air
SILENCE_THRESHOLD_DB = -45.0  # anything quieter than this counts as silence
SILENCE_PAD = 0.05  # keep a tiny breath at each end (seconds)

NUM_SCENES = 10
TARGET_SECONDS = 55
MUSIC_SECONDS = 90  # length of the generated ambient bed
MUSIC_VOLUME = 0.12  # background music level under the narration
MUSIC_FADE = 3.0  # fade-in / fade-out of the music (seconds)

WIDTH, HEIGHT = 1080, 1920
FPS = 30
SCENE_PAD = 0.25  # short pause at the tense beats, without dead air
IMAGE_WORKERS = 3
VIDEO_WORKERS = 2
VIDEO_POLL_SECONDS = 10
VIDEO_TIMEOUT = 900

# Appended to every image prompt so the city-law story keeps a consistent look and cast.
CHARACTER_ANCHOR = (
    "VISUAL CONSISTENCY: Use the supplied reference image for visual style and character continuity. "
    "Keep the same main character recognizable across all scenes, and keep recurring characters consistent. "
    "Show locations and details that belong to the city and its law. STRICTLY NO text, captions, or speech "
    "bubbles anywhere in the image."
)

QUALITY_GUARD = (
    "consistent character design, accurate scale, clean symmetrical face, no deformed limbs, "
    "no sudden changes in height or clothing"
)

STYLE_SUFFIX = (
    "cute 2D flat minimalist webcomic style, thick dark outlines, rosy cheeks, soft pastel palette, "
    "clean line-art, consistent style, vertical 9:16 composition, no text, no speech bubbles, no watermark"
)


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# OpenRouter helpers
# --------------------------------------------------------------------------- #
def read_api_key() -> str:
    load_dotenv(BASE_DIR / ".env")
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def get_api_key() -> str:
    key = read_api_key()
    if not key or key == "put_your_key_here":
        sys.exit("ERROR: set OPENROUTER_API_KEY in the .env file (get a key at https://openrouter.ai/keys).")
    return key


def api_error(resp: requests.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error", body)
        msg = err.get("message", err) if isinstance(err, dict) else err
    except ValueError:
        msg = resp.text[:300]
    return f"HTTP {resp.status_code}: {msg}"


def _extract_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise
        return json.loads(text[start : end + 1])


def _validate_scenes(data: dict) -> list[dict]:
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or len(scenes) < NUM_SCENES:
        raise ValueError(f"expected {NUM_SCENES} scenes, got {len(scenes) if isinstance(scenes, list) else 'none'}")
    cleaned = []
    for i, s in enumerate(scenes[:NUM_SCENES], 1):
        narration = str(s.get("narration", "")).strip()
        visual = str(s.get("visual_prompt", "")).strip()
        if not narration or not visual:
            raise ValueError(f"scene {i} is missing narration or visual_prompt")
        cleaned.append({"narration": narration, "visual_prompt": visual})
    return cleaned


def generate_script(api_key: str, rule: str) -> list[dict]:
    system = (
        "Write a 10-scene, ~55-second first-person short-form story about a city's unusual local law. "
        "The law supplied by the user is the central premise; do not replace it with an unrelated story.\n"
        "Story structure:\n"
        "- Scene 1 (Hook): Reveal the city's law and its surprising consequence.\n"
        "- Scenes 2-3 (Setup): Establish the city, its people, and how daily life is shaped by the law.\n"
        "- Scenes 4-7 (Escalation): Follow one main character as the law creates a tense, funny, or emotional problem.\n"
        "- Scene 8 (Reveal): Deliver an unexpected consequence or discovery connected to the law.\n"
        "- Scenes 9-10 (Cliffhanger + CTA): End on a strong unresolved choice and invite viewers to comment.\n"
        "Tone: Fast-paced, vivid, cinematic, and easy to follow. Keep every event connected to the city's law.\n"
        "You always answer with a single valid JSON object and nothing else."
    )
    user = f"""City law / story premise (may be written in any language, always output English): "{rule}"

Write a ~{TARGET_SECONDS}-second voiceover story about this law, split into exactly {NUM_SCENES} short scenes,
following the structure above. Treat the law as a real rule in the story's city, and show its effects through
specific events rather than explaining it abstractly. Every scene must continue directly from the previous one.

For EACH scene return:
- "narration": ONE short English sentence of 8-11 words, punchy, funny or emotional, easy to read aloud.
- "visual_prompt": a detailed English image prompt (35-60 words) describing the scene's subject, setting, camera angle and mood.
  Keep the main character recognizable and visually consistent across scenes. Use the same art direction throughout,
  while varying locations and framing to show different parts of the city and the consequences of its law.
  Make each image physically logical and consistent: correct scale, natural anatomy, and no unexplained changes
  in character appearance or clothing. {CHARACTER_ANCHOR}
  The image must contain no text, letters or signs with writing.
  Write in a polished, expressive illustration style with cinematic lighting and a consistent visual identity.

Return exactly this JSON shape:
{{"title": "short title", "scenes": [{{"narration": "...", "visual_prompt": "..."}}]}}"""

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                f"{OPENROUTER_URL}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": SCRIPT_MODEL,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.9,
                },
                timeout=120,
            )
            if resp.status_code in (401, 403):
                sys.exit(f"ERROR: OpenRouter rejected the API key ({api_error(resp)}).")
            if resp.status_code == 402:
                sys.exit(f"ERROR: OpenRouter account has insufficient credits ({api_error(resp)}).")
            if not resp.ok:
                raise RuntimeError(api_error(resp))
            content = resp.json()["choices"][0]["message"]["content"]
            return _validate_scenes(_extract_json(content))
        except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError, json.JSONDecodeError) as e:
            last_err = e
            log(f"  script attempt {attempt}/3 failed: {e}")
            time.sleep(2 * attempt)
    sys.exit(f"ERROR: could not generate a script: {last_err}")


def _fetch_image_bytes(item: dict) -> bytes:
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        r = requests.get(item["url"], timeout=120)
        r.raise_for_status()
        return r.content
    raise ValueError("image response had neither b64_json nor url")


def _data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def generate_image(api_key: str, prompt: str, out_path: Path, references: list[Path] | None = None) -> str:
    """Create one 9:16 image, trying each model in IMAGE_MODELS. Returns the model used."""
    full_prompt = (
        f"{prompt.rstrip('. ')}. {CHARACTER_ANCHOR.rstrip('. ')}. {QUALITY_GUARD}. {STYLE_SUFFIX}"
    )
    payload: dict = {"prompt": full_prompt, "aspect_ratio": "9:16"}
    if references:
        payload["input_references"] = [
            {"type": "image_url", "image_url": {"url": _data_url(ref)}} for ref in references
        ]
    errors: list[str] = []
    for model, extra in IMAGE_MODELS:
        for attempt in range(1, 3):
            try:
                resp = requests.post(
                    f"{OPENROUTER_URL}/images",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, **payload, **extra},
                    timeout=300,
                )
                if resp.status_code in (401, 402, 403):
                    raise SystemExit(f"ERROR: OpenRouter image request refused ({api_error(resp)}).")
                if resp.status_code in (400, 404):  # model unavailable / bad params -> next model
                    errors.append(f"{model}: {api_error(resp)}")
                    break
                if not resp.ok:
                    raise RuntimeError(api_error(resp))
                raw = _fetch_image_bytes(resp.json()["data"][0])
                Image.open(io.BytesIO(raw)).convert("RGB").save(out_path, "PNG")
                return model
            except SystemExit:
                raise
            except Exception as e:  # network hiccup, 429, 5xx, bad payload
                errors.append(f"{model} (try {attempt}): {e}")
                time.sleep(3 * attempt)
    raise RuntimeError("all image models failed:\n  " + "\n  ".join(errors))


def find_reference(prefix: str) -> Path | None:
    """Locate the reference image for `prefix`: prefer the exact <prefix>.png, else the newest <prefix>* image."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    exact = BASE_DIR / f"{prefix}.png"
    if exact.is_file():
        return exact
    matches = [
        p
        for p in BASE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts and p.name.lower().startswith(prefix.lower())
    ]
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def ensure_references() -> list[Path]:
    """Lock the reference images found in the folder; never generate new characters.

    `ch` is the primary style/character reference for the current webcomic story; the older
    `protagonist`/`character` files are only used as fallbacks.
    """
    style_ref = find_reference("ch")
    if style_ref is None:
        style_ref = find_reference("protagonist") or find_reference("character")
    if style_ref is None:
        sys.exit(f"ERROR: no 'ch*' (or 'protagonist*'/'character*') image found in {BASE_DIR}.")
    log(f"  reference (style + characters): {style_ref.name}")
    return [style_ref]


def generate_images(
    api_key: str, scenes: list[dict], references: list[Path] | None = None, skip_existing: bool = False
) -> list[Path]:
    paths = [IMAGES_DIR / f"scene_{i:02d}.png" for i in range(1, len(scenes) + 1)]

    def work(i: int) -> None:
        if skip_existing and is_fresh(paths[i]):
            log(f"  image {i + 1:02d}/{len(scenes)} already exists, skipped")
            return
        model = generate_image(api_key, scenes[i]["visual_prompt"], paths[i], references)
        log(f"  image {i + 1:02d}/{len(scenes)} done ({model})")

    with ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool:
        for f in [pool.submit(work, i) for i in range(len(scenes))]:
            f.result()
    return paths


def _video_get(api_key: str, link: str) -> requests.Response:
    if not link.startswith(f"{OPENROUTER_URL}/videos/"):
        raise ValueError(f"unexpected video URL: {link}")
    resp = requests.get(link, headers={"Authorization": f"Bearer {api_key}"}, allow_redirects=False, timeout=120)
    if resp.is_redirect:
        raise RuntimeError("unexpected redirect from the OpenRouter video API")
    resp.raise_for_status()
    return resp


def generate_video(api_key: str, image_path: Path, prompt: str, out_path: Path) -> None:
    """Animate one image into a VIDEO_SECONDS clip with the OpenRouter video API (image-to-video)."""
    data_url = "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode()
    payload = {
        "model": VIDEO_MODEL,
        "prompt": (
            f"{prompt.rstrip('. ')}. Subtle cinematic motion, gentle camera push-in, characters breathe and blink. "
            "Keep the art style and character designs consistent with the source frame; follow the scene setting."
        ),
        "frame_images": [{"type": "image_url", "image_url": {"url": data_url}, "frame_type": "first_frame"}],
        "duration": VIDEO_SECONDS,
        "resolution": "720p",
        "aspect_ratio": "9:16",
        "generate_audio": False,
    }
    resp = requests.post(
        f"{OPENROUTER_URL}/videos",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        allow_redirects=False,
        timeout=180,
    )
    if resp.status_code in (401, 403):
        raise SystemExit(f"ERROR: OpenRouter video request refused ({api_error(resp)}).")
    if resp.status_code == 402:
        # transient: in-flight requests can temporarily exhaust the credit headroom
        raise RuntimeError(f"insufficient credits / in-flight limit ({api_error(resp)})")
    if not resp.ok:
        raise RuntimeError(api_error(resp))

    job = resp.json()
    polling_url = job["polling_url"]
    deadline = time.time() + VIDEO_TIMEOUT
    while True:
        if time.time() > deadline:
            raise RuntimeError(f"video job {job['id']} timed out after {VIDEO_TIMEOUT}s")
        time.sleep(VIDEO_POLL_SECONDS)
        status = _video_get(api_key, polling_url).json()
        state = status.get("status")
        if state == "completed":
            urls = status.get("unsigned_urls") or []
            if not urls:
                raise RuntimeError("video job completed without an output URL")
            out_path.write_bytes(_video_get(api_key, urls[0]).content)
            return
        if state in ("failed", "cancelled", "expired"):
            raise RuntimeError(f"video job {state}: {status.get('error', 'unknown error')}")


def video_targets(scene_count: int) -> list[int]:
    """Resolve VIDEO_SCENES to 0-based indices, supporting negative (from-the-end) numbers."""
    targets = []
    for n in VIDEO_SCENES:
        i = n - 1 if n > 0 else scene_count + n
        if 0 <= i < scene_count and i not in targets:
            targets.append(i)
    return targets


def generate_videos(
    api_key: str,
    scenes: list[dict],
    image_paths: list[Path],
    skip_existing: bool = False,
    only: list[int] | None = None,
) -> dict[int, Path]:
    """Animate the key scenes; returns {scene_index: clip_path}. Failures fall back to the still image."""
    targets = video_targets(len(scenes))
    if only is not None:
        targets = [i for i in targets if i in only]
    results: dict[int, Path] = {}

    def work(i: int) -> None:
        out = VIDEOS_DIR / f"scene_{i + 1:02d}.mp4"
        if skip_existing and is_fresh(out):
            results[i] = out
            log(f"[VIDEO OK] Scene {i + 1} animated (existing clip reused)")
            return
        last_err: Exception | None = None
        for attempt in range(1, VIDEO_RETRIES + 1):
            try:
                generate_video(api_key, image_paths[i], scenes[i]["visual_prompt"], out)
                results[i] = out
                log(f"[VIDEO OK] Scene {i + 1} animated ({VIDEO_MODEL})")
                return
            except SystemExit:
                raise
            except Exception as e:
                last_err = e
                log(f"[VIDEO RETRY] Scene {i + 1} attempt {attempt}/{VIDEO_RETRIES} failed: {e}")
                if attempt < VIDEO_RETRIES:
                    time.sleep(VIDEO_RETRY_DELAY)
        log(f"[VIDEO FAILED] Scene {i + 1} error: {last_err}")

    with ThreadPoolExecutor(max_workers=VIDEO_WORKERS) as pool:
        for f in [pool.submit(work, i) for i in targets]:
            f.result()
    return results


# --------------------------------------------------------------------------- #
# Offline test helpers (--mock)
# --------------------------------------------------------------------------- #
MOCK_SCENES = [
    "In Greyhaven, every door must stay open after sunset.",
    "At first, everyone called it the friendliest law in town.",
    "Then I noticed one house had been locked for weeks.",
    "My neighbor said the family inside had vanished overnight.",
    "I asked why nobody had reported it to the city.",
    "They said the law forbids closing doors, not entering homes.",
    "That night, I stepped inside and heard someone whisper.",
    "The voice came from behind a door marked with my name.",
    "I reached for the handle, and every open door slammed.",
    "Now the whole city is looking for whoever broke the rule.",
]


def mock_script() -> list[dict]:
    return [{"narration": n, "visual_prompt": f"mock scene {i}"} for i, n in enumerate(MOCK_SCENES, 1)]


def mock_image(index: int, out_path: Path) -> None:
    rng = np.random.default_rng(index)
    y = np.linspace(0, 1, 2400)[:, None, None]
    base = np.array([20 + index * 6, 18, 40 + index * 8], dtype=float)
    img = base * (1 - y) + np.array([5, 5, 10]) * y
    img = np.broadcast_to(img, (2400, 1350, 3)).copy()
    img += rng.normal(0, 6, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for _ in range(25):  # a few shapes so zoom/pan motion is visible
        x, yy, r = rng.integers(0, 1350), rng.integers(0, 2400), rng.integers(40, 220)
        d.ellipse((x - r, yy - r, x + r, yy + r), outline=(120, 100, 160), width=6)
    im.save(out_path, "PNG")


# --------------------------------------------------------------------------- #
# Audio (edge-tts)
# --------------------------------------------------------------------------- #
def trim_silence(path: Path) -> None:
    """Cut leading/trailing silence from an audio file in place (ffmpeg, no re-encode of the middle)."""
    if not TRIM_SILENCE:
        return
    import subprocess

    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    trimmed = path.with_name(path.stem + "_trim" + path.suffix)
    filt = (
        f"silenceremove=start_periods=1:start_duration=0:start_threshold={SILENCE_THRESHOLD_DB}dB"
        f":detection=peak,areverse,"
        f"silenceremove=start_periods=1:start_duration=0:start_threshold={SILENCE_THRESHOLD_DB}dB"
        f":detection=peak,areverse"
    )
    try:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-af", filt,
             "-codec:a", "libmp3lame", "-b:a", "192k", str(trimmed)],
            check=True,
            capture_output=True,
        )
        if trimmed.exists() and trimmed.stat().st_size > 0:
            trimmed.replace(path)
        else:
            trimmed.unlink(missing_ok=True)
    except Exception as e:  # never fail the run over a trim
        trimmed.unlink(missing_ok=True)
        log(f"  silence trim skipped for {path.name}: {e}")


async def _tts_one(text: str, path: Path) -> None:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            await edge_tts.Communicate(text, VOICE, rate=VOICE_RATE, pitch=VOICE_PITCH).save(str(path))
            if path.exists() and path.stat().st_size > 0:
                trim_silence(path)
                return
            raise RuntimeError("empty audio file")
        except Exception as e:
            last = e
            await asyncio.sleep(2 * attempt)
    raise RuntimeError(f"edge-tts failed for '{text[:40]}...': {last}")


async def _tts_all(scenes: list[dict], paths: list[Path], indices: list[int] | None = None) -> None:
    sem = asyncio.Semaphore(4)
    todo = list(range(len(scenes))) if indices is None else indices

    async def run(i: int) -> None:
        async with sem:
            await _tts_one(scenes[i]["narration"], paths[i])
            log(f"  audio {i + 1:02d}/{len(scenes)} done")

    await asyncio.gather(*(run(i) for i in todo))


def generate_audio(scenes: list[dict], skip_existing: bool = False) -> list[Path]:
    paths = [AUDIO_DIR / f"scene_{i:02d}.mp3" for i in range(1, len(scenes) + 1)]
    if skip_existing:
        missing = [i for i, p in enumerate(paths) if not is_fresh(p)]
        if not missing:
            log("  all narration files already exist, skipped")
            return paths
        log(f"  narration: {len(paths) - len(missing)} reused, generating {len(missing)}")
        asyncio.run(_tts_all(scenes, paths, missing))
        return paths
    asyncio.run(_tts_all(scenes, paths))
    return paths


# --------------------------------------------------------------------------- #
# Background music (generated locally, no API cost)
# --------------------------------------------------------------------------- #
def _write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    import wave

    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def _encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    import subprocess

    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(wav_path),
         "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
        check=True,
        capture_output=True,
    )


def _synth_music(seconds: float, rate: int = 44100) -> np.ndarray:
    """Soft, mysterious ambient bed: sustained minor chords, sparse bells, light noise."""
    rng = np.random.default_rng(7)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    out = np.zeros(n)

    # A minor / F major / D minor / E minor progression, one chord per bar
    chords = [
        (220.00, 261.63, 329.63),  # Am
        (174.61, 220.00, 261.63),  # F
        (146.83, 174.61, 220.00),  # Dm
        (164.81, 196.00, 246.94),  # Em
    ]
    bar = seconds / len(chords)
    attack, release = 2.5, 3.0

    for b, chord in enumerate(chords):
        i0 = int(b * bar * rate)
        i1 = min(n, int((b * bar + bar + release) * rate))  # overlap into the next bar
        if i1 <= i0:
            continue
        tt = np.arange(i1 - i0) / rate
        env = np.ones_like(tt)
        a = min(int(attack * rate), len(env) // 2)
        r = min(int(release * rate), len(env) // 2)
        env[:a] = np.linspace(0, 1, a)
        env[-r:] = np.linspace(1, 0, r)
        wave = np.zeros_like(tt)
        for k, freq in enumerate(chord):
            amp = 0.5 - 0.1 * k
            wave += amp * (np.sin(2 * np.pi * freq * tt) + 0.6 * np.sin(2 * np.pi * freq * 1.003 * tt))
            wave += 0.25 * amp * np.sin(2 * np.pi * freq / 2 * tt)  # sub octave
        out[i0:i1] += env * wave

    out *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.06 * t)  # slow tremolo

    def bell(freq: float, start: float, dur: float, amp: float) -> None:
        i0, i1 = int(start * rate), min(n, int((start + dur) * rate))
        if i1 <= i0:
            return
        tt = np.arange(i1 - i0) / rate
        env = np.exp(-1.6 * tt) * (1 - np.exp(-40 * tt))
        out[i0:i1] += amp * env * (np.sin(2 * np.pi * freq * tt) + 0.3 * np.sin(2 * np.pi * 2.01 * freq * tt))

    for b, chord in enumerate(chords):  # sparse high bells for the eerie feel
        for j in range(3):
            bell(chord[j % 3] * 4, b * bar + 2.0 + j * 2.5, 3.0, 0.05)

    noise = rng.normal(0, 1, n)  # airy noise bed
    noise = np.convolve(noise, np.ones(2200) / 2200, mode="same")
    out += 0.04 * noise

    # even loudness: normalize to a target RMS, then soft-limit the peaks
    rms = float(np.sqrt((out**2).mean()))
    if rms > 1e-9:
        out *= 0.18 / rms
    out = np.tanh(out)

    # global fade-in / fade-out
    fade = int(MUSIC_FADE * rate)
    if fade * 2 < n:
        out[:fade] *= np.linspace(0, 1, fade)
        out[-fade:] *= np.linspace(1, 0, fade)
    return np.stack([out * 0.9, out], axis=1)  # slight stereo width


def ensure_music() -> Path:
    """Create bg_music.mp3 once (90s, faded) if it is not already in the folder."""
    if MUSIC_FILE.exists():
        log(f"  using existing {MUSIC_FILE.name}")
        return MUSIC_FILE
    log(f"  generating {MUSIC_FILE.name} ({MUSIC_SECONDS}s ambient bed)...")
    wav = MUSIC_FILE.with_suffix(".wav")
    _write_wav(wav, _synth_music(MUSIC_SECONDS), 44100)
    _encode_mp3(wav, MUSIC_FILE)
    wav.unlink(missing_ok=True)
    log(f"  {MUSIC_FILE.name} created")
    return MUSIC_FILE


def music_track(duration: float) -> AudioFileClip:
    """Loop/trim the ambient bed to the video length, at MUSIC_VOLUME, with smooth fades."""
    music = AudioFileClip(str(ensure_music()))
    if music.duration < duration:
        music = music.with_effects([afx.AudioLoop(duration=duration)])
    music = music.subclipped(0, duration).with_volume_scaled(MUSIC_VOLUME)
    fade = min(MUSIC_FADE, duration / 4)
    return music.with_effects([afx.AudioFadeIn(fade), afx.AudioFadeOut(fade)])


# --------------------------------------------------------------------------- #
# Video assembly
# --------------------------------------------------------------------------- #
def cover_crop(img: Image.Image) -> Image.Image:
    """Center-crop to 9:16 and make sure it is at least WIDTH x HEIGHT."""
    w, h = img.size
    target = WIDTH / HEIGHT
    if w / h > target:
        new_w = round(h * target)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = round(w / target)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    if img.width < WIDTH:
        img = img.resize((WIDTH, HEIGHT), Image.LANCZOS)
    return img


def ken_burns_clip(image_path: Path, duration: float, index: int) -> VideoClip:
    """Slow, smooth camera move over a still: zoom-in, zoom-out and gentle left/right pans.

    The move cycles deterministically per scene index so the 8 non-animated scenes never repeat
    the same motion back to back, and a small vertical drift keeps every shot feeling alive.
    """
    base = cover_crop(Image.open(image_path).convert("RGB"))
    bw, bh = base.size
    mode = index % 4
    if mode == 0:  # zoom in
        z_start, z_end, px_start, px_end = 1.0, 1.16, 0.0, 0.0
    elif mode == 1:  # zoom out
        z_start, z_end, px_start, px_end = 1.16, 1.0, 0.0, 0.0
    elif mode == 2:  # gentle pan left
        z_start, z_end, px_start, px_end = 1.10, 1.10, 1.0, -1.0
    else:  # gentle pan right
        z_start, z_end, px_start, px_end = 1.10, 1.10, -1.0, 1.0
    py_start, py_end = (0.35, -0.35) if index % 2 else (-0.35, 0.35)

    def make_frame(t: float) -> np.ndarray:
        p = min(max(t / duration, 0.0), 1.0)
        p = p * p * (3 - 2 * p)  # smoothstep
        z = z_start + (z_end - z_start) * p
        cw, ch = bw / z, bh / z
        # drift across the frame; always stays inside the image
        pan_x = px_start + (px_end - px_start) * p
        pan_y = py_start + (py_end - py_start) * p
        cx = bw / 2 + pan_x * (bw - cw) / 2 * 0.7
        cy = bh / 2 + pan_y * (bh - ch) / 2 * 0.7
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        return np.asarray(base.resize((WIDTH, HEIGHT), Image.BICUBIC, box=box))

    return VideoClip(make_frame, duration=duration)


def animated_clip(video_path: Path, duration: float) -> VideoClip:
    """Stretch a generated clip smoothly to the scene's exact duration and cover-crop to 1080x1920."""
    clip = VideoFileClip(str(video_path))
    if abs(clip.duration - duration) > 0.01:
        clip = clip.with_speed_scaled(final_duration=duration)
    scale = max(WIDTH / clip.w, HEIGHT / clip.h)
    return clip.resized((round(clip.w * scale), round(clip.h * scale))).cropped(
        x_center=clip.w * scale / 2, y_center=clip.h * scale / 2, width=WIDTH, height=HEIGHT
    )


def build_video(
    image_paths: list[Path],
    audio_paths: list[Path],
    video_paths: dict[int, Path],
    output_path: Path | None = None,
) -> Path:
    clips, audios, sources = [], [], []
    for i, (img, aud) in enumerate(zip(image_paths, audio_paths)):
        audio = AudioFileClip(str(aud))
        audios.append(audio)
        duration = audio.duration + SCENE_PAD
        if i in video_paths:
            scene_clip = animated_clip(video_paths[i], duration)
            sources.append(scene_clip)
            log(f"  scene {i + 1:02d}: animated clip {video_paths[i].name}")
        else:
            scene_clip = ken_burns_clip(img, duration, i)
            log(f"  scene {i + 1:02d}: still image {img.name} (Ken Burns)")
        clips.append(scene_clip.with_duration(duration).with_audio(audio))

    final = concatenate_videoclips(clips, method="compose")
    log(f"  total duration: {final.duration:.1f}s")

    music = music_track(final.duration)
    narration = final.audio
    final = final.with_audio(CompositeAudioClip([narration, music]) if narration else music)
    log(f"  background music mixed at {int(MUSIC_VOLUME * 100)}% volume")

    target = output_path or timestamped_output()
    target.parent.mkdir(parents=True, exist_ok=True)
    final.write_videofile(
        str(target),
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        preset="medium",
        threads=os.cpu_count() or 4,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        logger="bar",
    )
    if target != OUTPUT_FILE:
        shutil.copyfile(target, OUTPUT_FILE)
    log(f"  saved: {target}")
    final.close()
    music.close()
    for a in audios:
        a.close()
    for c in sources:
        c.close()
    return target


# --------------------------------------------------------------------------- #
def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def load_script() -> list[dict]:
    if not SCRIPT_FILE.exists():
        sys.exit(f"ERROR: {SCRIPT_FILE.name} not found - run the full pipeline once first.")
    return _validate_scenes(json.loads(SCRIPT_FILE.read_text(encoding="utf-8")))


# Files older than this belong to a previous story and must be regenerated.
FRESH_SINCE: float = 0.0


def set_fresh_since() -> None:
    """Anything older than script.json is stale (left over from a previous story)."""
    global FRESH_SINCE
    FRESH_SINCE = SCRIPT_FILE.stat().st_mtime if SCRIPT_FILE.exists() else 0.0


def is_fresh(path: Path) -> bool:
    """True when the file exists and was produced for the current script."""
    return path.exists() and path.stat().st_mtime >= FRESH_SINCE


def purge_stale_assets() -> None:
    """Delete scene_* images/videos/narration left over from a previous story.

    Anything older than script.json belongs to the previous run, so it is removed instead of
    being silently reused (the new script has different scenes and a different voice rate).
    """
    removed = 0
    for folder in (IMAGES_DIR, VIDEOS_DIR, AUDIO_DIR):
        if not folder.exists():
            continue
        for path in folder.glob("scene_*"):
            if path.is_file() and not is_fresh(path):
                path.unlink()
                removed += 1
    if removed:
        log(f"  removed {removed} stale scene_* file(s) from the previous run")


def timestamped_output() -> Path:
    """Save each render into output/ with a date+time stamp, keeping final_short.mp4 as the latest copy."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    return OUTPUT_DIR / f"final_short_{stamp}.mp4"


def existing_assets(scenes: list[dict]) -> tuple[list[Path], dict[int, Path]]:
    """Collect the images/videos already on disk, without calling OpenRouter."""
    image_paths = [IMAGES_DIR / f"scene_{i:02d}.png" for i in range(1, len(scenes) + 1)]
    missing = [p.name for p in image_paths if not p.exists()]
    if missing:
        sys.exit(f"ERROR: missing images in {IMAGES_DIR.name}/: {', '.join(missing)}")
    video_paths = {
        i: VIDEOS_DIR / f"scene_{i + 1:02d}.mp4"
        for i in range(len(scenes))
        if (VIDEOS_DIR / f"scene_{i + 1:02d}.mp4").exists()
    }
    return image_paths, video_paths


def approve_script(scenes: list[dict], auto_yes: bool) -> None:
    log("\n--- Narration script ---")
    for i, s in enumerate(scenes, 1):
        log(f"{i:02d}. {s['narration']}")
    log("------------------------")
    if auto_yes:
        log("Script auto-approved (--yes).")
        return
    answer = input("Approve script? (y/n): ").strip().lower()
    if answer not in ("y", "yes"):
        sys.exit("Script rejected - stopping before any images were generated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a narrated short video about a city's unusual law.")
    parser.add_argument("--rule", help="the city's law or story premise (skips the prompt)")
    parser.add_argument("--mock", action="store_true", help="canned script + placeholder images, no OpenRouter calls")
    parser.add_argument(
        "--rebuild-audio",
        action="store_true",
        help="re-render only the narration and rebuild the video from the existing script/images/videos (no OpenRouter calls)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing run: reuse script.json and skip images/videos/narration that already exist",
    )
    parser.add_argument("--yes", action="store_true", help="auto-approve the generated script (no y/n prompt)")
    args = parser.parse_args()

    if args.rebuild_audio:
        scenes = load_script()
        image_paths, video_paths = existing_assets(scenes)
        log(f"[1/2] Re-generating narration with {VOICE}...")
        reset_dir(AUDIO_DIR)
        audio_paths = generate_audio(scenes)
        log("[2/2] Rendering video...")
        build_video(image_paths, audio_paths, video_paths)
        log(f"\nDone: {OUTPUT_FILE}")
        return

    api_key = "" if args.mock else get_api_key()
    rule = args.rule or ("every door must stay open after sunset" if args.mock else "")
    if args.resume or SCRIPT_FILE.exists():
        scenes = load_script()
        set_fresh_since()
        IMAGES_DIR.mkdir(exist_ok=True)
        VIDEOS_DIR.mkdir(exist_ok=True)
        AUDIO_DIR.mkdir(exist_ok=True)
        purge_stale_assets()
        log(f"[1/6] Using the existing {SCRIPT_FILE.name} ({len(scenes)} scenes) - no AI story generation")
        approve_script(scenes, args.yes)
    else:
        while not rule.strip():
            rule = input(
                "What is the city's law? (e.g. 'every door must stay open after sunset'): "
            ).strip()
        reset_dir(IMAGES_DIR)
        reset_dir(VIDEOS_DIR)
        reset_dir(AUDIO_DIR)
        log(f"[1/6] Writing script for rule: {rule}")
        scenes = mock_script() if args.mock else generate_script(api_key, rule)
        SCRIPT_FILE.write_text(
            json.dumps({"rule": rule, "scenes": scenes}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        set_fresh_since()
        approve_script(scenes, args.yes)

    # Reuse anything already produced for this script; only missing/stale files are generated.
    reuse = True

    log("[2/6] Loading the reference images...")
    references = None if args.mock else ensure_references()

    log("[3/6] Generating images...")
    if args.mock:
        image_paths = [IMAGES_DIR / f"scene_{i:02d}.png" for i in range(1, len(scenes) + 1)]
        for i, p in enumerate(image_paths):
            if not (reuse and is_fresh(p)):
                mock_image(i, p)
    else:
        image_paths = generate_images(api_key, scenes, references, skip_existing=reuse)

    log(f"[4/6] Animating key scenes {[i + 1 for i in video_targets(len(scenes))]}...")
    video_paths = {} if args.mock else generate_videos(api_key, scenes, image_paths, skip_existing=reuse)

    log("[5/6] Generating narration...")
    audio_paths = generate_audio(scenes, skip_existing=reuse)

    log("[6/6] Rendering video...")
    build_video(image_paths, audio_paths, video_paths)
    log(f"\nDone: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
