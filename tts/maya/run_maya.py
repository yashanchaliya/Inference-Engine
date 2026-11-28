"""Maya TTS server: the Maya engine (maya3.server, vendored unchanged in ./engine) with an application-level API key and voices that survive restarts.

Every route except /health requires `Authorization: Bearer $MAYA_API_KEY` (HTTP and the
/v1/tts/stream WebSocket handshake alike); voice-agent's Maya client already sends it from the
connection's api_key. Takes the same CLI flags as `python -m maya3.server`.

Registered voices (clones) live only in the server's memory, so a restart used to drop them. Every
successful POST /v1/voices now also saves the reference audio + settings under $MAYA_VOICES_DIR
(default ./voices), DELETE /v1/voices/{id} removes them, and startup re-registers them before the
server reports ready. The clone bucket (gs://clone_voices_in) stays the master copy; this is the
local copy that makes a restart invisible.
"""
import asyncio
import hmac
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from aiohttp import web

# The TTS engine (maya3 + serve/tts/scripts/configs) is vendored in ./engine; import it from there, not the venv.
sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
import maya3.server as srv  # noqa: E402

KEY = os.environ.get("MAYA_API_KEY", "")
if len(KEY) < 24:
    sys.exit("MAYA_API_KEY must be set (24+ chars)")
EXPECTED = f"Bearer {KEY}".encode()
OPEN_PATHS = {"/health"}
VOICES_DIR = Path(os.environ.get("MAYA_VOICES_DIR", Path(__file__).resolve().parent / "voices"))
VOICES_FILE = VOICES_DIR / "voices.json"
VOICES_PATH = "/v1/voices"
LAG_WARN_S = int(os.environ.get("LOOP_LAG_WARN_MS", "50")) / 1000  # 0 disables the loop watchdog
log = logging.getLogger("maya")
_store_lock = asyncio.Lock()


# === API key =====================================================================================

@web.middleware
async def require_api_key(request, handler):
    if request.path not in OPEN_PATHS:
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), EXPECTED):
            log.warning("rejected %s %s from %s", request.method, request.path, request.remote)
            return web.json_response({"error": "unauthorized"}, status=401)
    return await handler(request)


# === Voice persistence ===========================================================================

def _read_store() -> list:
    try:
        return json.loads(VOICES_FILE.read_text())["voices"]
    except FileNotFoundError:
        return []


def _write_store(voices: list) -> None:
    """Atomic: write a temp file and rename it, so a crash never leaves a half-written voices.json."""
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = VOICES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"voices": voices}, ensure_ascii=False, indent=1))
    tmp.replace(VOICES_FILE)


def _save_voice(voice_id: str, mode: str, lang, ref_text, audio: bytes | None) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"voice_id": voice_id, "mode": mode, "lang": lang, "ref_text": ref_text, "saved_at": int(time.time())}
    if audio is not None:
        audio_file = f"{voice_id}.audio"  # voice ids are [A-Za-z0-9_.-], checked by the server
        (VOICES_DIR / audio_file).write_bytes(audio)
        entry["audio"] = audio_file
    _write_store([v for v in _read_store() if v["voice_id"] != voice_id] + [entry])


def _forget_voice(voice_id: str) -> None:
    voices = _read_store()
    if any(v["voice_id"] == voice_id for v in voices):
        _write_store([v for v in voices if v["voice_id"] != voice_id])
    (VOICES_DIR / f"{voice_id}.audio").unlink(missing_ok=True)


_original_voice_fields = srv.Maya3Server._voice_fields


async def _voice_fields(self, request):
    """Same parsing as maya3; also keeps the parsed fields + audio on the request for persist_voices."""
    fields, audio = await _original_voice_fields(self, request)
    request["maya_voice"] = (fields, audio)
    return fields, audio


srv.Maya3Server._voice_fields = _voice_fields


@web.middleware
async def persist_voices(request, handler):
    response = await handler(request)
    try:
        if request.method == "POST" and request.path == VOICES_PATH and response.status == 201:
            fields, audio = request["maya_voice"]
            body = json.loads(response.body)
            ref_text = fields.get("ref_text")
            async with _store_lock:
                await asyncio.to_thread(
                    _save_voice, body["id"], body["mode"], fields.get("lang") or fields.get("language"),
                    ref_text.strip() if isinstance(ref_text, str) else None, audio,
                )
            log.info("saved voice %s (%s) for restarts", body["id"], body["mode"])
        elif request.method == "DELETE" and request.path.startswith(VOICES_PATH + "/") and response.status == 200:
            voice_id = request.match_info.get("voice_id")
            if voice_id:
                async with _store_lock:
                    await asyncio.to_thread(_forget_voice, voice_id)
                log.info("forgot voice %s", voice_id)
    except Exception:  # never fail the request because the local copy couldn't be written
        log.exception("could not update the saved voices for %s %s", request.method, request.path)
    return response


def load_saved_voices(tts, path):
    """Startup: re-register every saved voice. One bad entry is logged and skipped, never fatal."""
    try:
        voices = json.loads(Path(path).read_text())["voices"]
    except FileNotFoundError:
        return
    restored = 0
    for entry in voices:
        try:
            ref = None
            if entry.get("audio"):
                ref = srv._decode_audio((Path(path).parent / entry["audio"]).read_bytes())
            tts.register_voice(entry["voice_id"], ref_audio=ref, ref_text=entry.get("ref_text"),
                               lang=entry.get("lang"), mode=entry.get("mode") or "icl_spk")
            restored += 1
        except Exception:
            log.exception("could not restore saved voice %s; skipping it", entry.get("voice_id"))
    log.info("restored %d of %d saved voices from %s", restored, len(voices), path)


srv.load_voices_file = load_saved_voices  # maya3's --voices loader, made tolerant and fed our store


# === Event-loop watchdog =========================================================================

async def _start_loop_watchdog(app):
    """A thread pings the loop; when a ping goes unanswered for LAG_WARN_S it grabs the loop thread's
    stack (whatever is blocking it), waits for the loop to recover, and logs the stall and the stack."""
    if LAG_WARN_S <= 0:
        return
    loop = asyncio.get_running_loop()
    loop_tid = threading.get_ident()

    def watch():
        while not loop.is_closed():
            t0 = time.perf_counter()
            replied = threading.Event()
            try:
                loop.call_soon_threadsafe(replied.set)
            except RuntimeError:  # loop closed
                return
            if not replied.wait(LAG_WARN_S):
                frame = sys._current_frames().get(loop_tid)
                stack = "".join(traceback.format_stack(frame)) if frame else "<loop thread gone>\n"
                while not replied.wait(1.0):  # don't hang forever if the loop dies while stalled
                    if loop.is_closed():
                        return
                log.warning("event loop stalled %.0f ms; it was in:\n%s", (time.perf_counter() - t0) * 1000, stack)
            time.sleep(0.1)

    threading.Thread(target=watch, daemon=True, name="loop-watchdog").start()
    log.info("loop watchdog on (warn at %.0f ms)", LAG_WARN_S * 1000)


# === Startup =====================================================================================

_run_app = web.run_app


def run_app(app, *args, **kwargs):
    app.middlewares.append(require_api_key)  # before the app freezes at startup
    app.middlewares.append(persist_voices)  # inside the auth check: only authorised changes are saved
    app.on_startup.append(_start_loop_watchdog)  # after maya3's own startup, so model load isn't reported
    return _run_app(app, *args, **kwargs)


srv.web.run_app = run_app

if __name__ == "__main__":
    if "--voices" not in sys.argv:
        sys.argv += ["--voices", str(VOICES_FILE)]
    srv.main()
