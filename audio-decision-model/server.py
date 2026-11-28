"""WebSocket server: stream audio in, get schema-shaped JSON out.

A client opens a WebSocket, sends a `start` message carrying a JSON schema,
then streams audio. The server accumulates the audio. When the client sends
`generate` (or `stop`), the accumulated audio plus the schema go to the model
and one JSON object matching the schema comes back on the same socket.
Set `interval_s` in `start` to also get a fresh result every N seconds while
audio is still arriving.

The model is reached over an OpenAI-compatible chat-completions endpoint:
Gemini 3.8 Flash on the LiveKit gateway by default. Point LLM_BASE_URL and
LLM_MODEL at another endpoint (for example a model served on this box) to swap it.

Client -> server
  text    {"type":"start", "schema":{...},
           "sample_rate":16000, "channels":1, "encoding":"pcm_s16le"|"mulaw",
           "interval_s":0, "window_s":0, "instructions":"optional guidance",
           "token":"only if WS_AUTH_TOKEN is set"}
  binary  raw audio bytes in the declared encoding, any chunk size
  text    {"type":"audio","data":"<base64 audio>"}      for clients without binary frames
  text    {"type":"generate"}                            analyse what has accumulated, keep the socket open
          {"type":"generate","schema":{...}}             same, with a one-off schema
  text    {"type":"schema","schema":{...}}               replace the schema for later results
  text    {"type":"reset"}                               drop accumulated audio (new speaker / new call)
  text    {"type":"stop"}                                final result over all kept audio, then close

Server -> client
  {"type":"ready", ...effective settings}
  {"type":"result","seq":1,"final":false,"trigger":"generate"|"interval"|"stop",
   "audio_start_s":0.0,"audio_end_s":42.3,"latency_ms":2100,"model":"...","data":{...}}
  {"type":"error","message":"..."}

`interval_s`: 0 (default) = only answer on generate/stop. >0 = also answer every N seconds.
`window_s`:   0 (default) = analyse everything accumulated. >0 = only the most recent N seconds.

Environment
  LLM_BASE_URL    default https://agent-gateway.livekit.cloud/v1
  LLM_API_KEY     bearer token for that endpoint
  LLM_MODEL       default google/gemini-3.8-flash
  LLM_TIMEOUT_S   default 60
  WS_HOST         default 0.0.0.0
  WS_PORT         default 8765
  WS_AUTH_TOKEN   optional; if set, `start` must carry the same token
  MAX_KEEP_S      default 600; older audio is dropped beyond this per connection
"""
import array
import asyncio
import base64
import hmac
import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import wave

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from loop_watchdog import start_loop_watchdog

GATEWAY_URL = os.environ.get("LLM_BASE_URL", "https://agent-gateway.livekit.cloud/v1").rstrip("/")
GATEWAY_KEY = os.environ.get("LLM_API_KEY", "")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "google/gemini-3.8-flash")
# model name -> (base URL, bearer token); add entries here to offer more models
MODELS = {DEFAULT_MODEL: (GATEWAY_URL, GATEWAY_KEY)}
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "60"))
HOST = os.environ.get("WS_HOST", "0.0.0.0")
PORT = int(os.environ.get("WS_PORT", "8765"))
AUTH_TOKEN = os.environ.get("WS_AUTH_TOKEN", "")
MAX_KEEP_S = float(os.environ.get("MAX_KEEP_S", "600"))

MIN_AUDIO_S = 1.0   # refuse to analyse less audio than this
MIN_NEW_S = 1.0     # interval ticks: skip unless this much new audio arrived
SILENCE_RMS = 120   # interval ticks: skip when the new audio is quieter than this (16-bit scale)

log = logging.getLogger("audio-characteristics")

BASE_PROMPT = (
    "You are an audio analyst. Listen to the audio and fill the JSON schema from what you HEAR "
    "(voice, tone, pace, sound quality), not only from the words. "
    "Fill every field. If something cannot be judged from this audio, use the schema's "
    "unknown/neutral value rather than guessing. Reply with only the JSON object."
)


def _ulaw_table():
    table = []
    for byte in range(256):
        u = ~byte & 0xFF
        t = ((u & 0x0F) << 3) + 0x84
        t <<= (u & 0x70) >> 4
        table.append((0x84 - t) if (u & 0x80) else (t - 0x84))
    return table


ULAW = _ulaw_table()


def ulaw_to_pcm16(data: bytes) -> bytes:
    return array.array("h", (ULAW[b] for b in data)).tobytes()


def rms(pcm: bytes) -> float:
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not samples:
        return 0.0
    step = max(1, len(samples) // 4000)  # a subsample is enough for a silence gate
    picked = samples[::step]
    return (sum(s * s for s in picked) / len(picked)) ** 0.5


def to_wav(pcm: bytes, sample_rate: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def call_llm(wav: bytes, schema: dict, instructions: str, model: str) -> dict:
    """Blocking model call. Returns {"data":..., "model":...}; raises RuntimeError on failure."""
    prompt = BASE_PROMPT + ("\n" + instructions if instructions else "") + "\nSchema: " + json.dumps(schema)
    base_url, api_key = MODELS[model]
    body = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}},
        ]}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "characteristics", "strict": True, "schema": schema}},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    last = "no attempt made"
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
                d = json.load(r)
            text = (d["choices"][0]["message"].get("content") or "").strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # some routes fence the JSON
            return {"data": json.loads(text), "model": d.get("model")}
        except urllib.error.HTTPError as e:
            last = "model endpoint HTTP %s: %s" % (e.code, e.read()[:300].decode("utf-8", "replace"))
            if e.code < 500 and e.code != 429:
                break  # a bad request will not get better on retry
        except Exception as e:  # timeout, connection reset, reply that is not JSON
            last = "%s: %s" % (type(e).__name__, e)
        time.sleep(0.5)
    raise RuntimeError(last)


class Session:
    def __init__(self, ws):
        self.ws = ws
        self.schema = None
        self.model = DEFAULT_MODEL
        self.instructions = ""
        self.sample_rate = 16000
        self.channels = 1
        self.encoding = "pcm_s16le"
        self.interval_s = 0.0
        self.window_s = 0.0
        self.pcm = bytearray()
        self.dropped_bytes = 0      # trimmed from the front once MAX_KEEP_S is exceeded
        self.analysed_bytes = 0     # absolute position covered by the last result
        self.seq = 0
        self.lock = asyncio.Lock()  # one model call at a time per connection

    @property
    def bps(self):
        return self.sample_rate * self.channels * 2

    @property
    def total_bytes(self):
        return self.dropped_bytes + len(self.pcm)

    def add_audio(self, data: bytes):
        if self.encoding == "mulaw":
            data = ulaw_to_pcm16(data)
        self.pcm.extend(data)
        over = len(self.pcm) - int(MAX_KEEP_S * self.bps)
        if over > 0:
            over -= over % (2 * self.channels)
            del self.pcm[:over]
            self.dropped_bytes += over

    def reset(self):
        self.dropped_bytes = self.total_bytes
        self.analysed_bytes = self.dropped_bytes
        self.pcm = bytearray()

    async def send(self, obj):
        await self.ws.send(json.dumps(obj, ensure_ascii=False))

    async def generate(self, trigger, schema=None):
        """Analyse accumulated audio and send one result. trigger: generate | interval | stop."""
        async with self.lock:
            schema = schema or self.schema
            frame = 2 * self.channels
            end_abs = self.total_bytes - (self.total_bytes % frame)
            kept_s = (end_abs - self.dropped_bytes) / self.bps
            if kept_s < MIN_AUDIO_S:
                if trigger != "interval":
                    await self.send({"type": "error",
                                     "message": "only %.2fs of audio accumulated; need %.1fs" % (kept_s, MIN_AUDIO_S)})
                return
            if trigger == "interval":
                if (end_abs - self.analysed_bytes) / self.bps < MIN_NEW_S:
                    return
                new_from = max(self.analysed_bytes, self.dropped_bytes) - self.dropped_bytes
                if rms(bytes(self.pcm[new_from:end_abs - self.dropped_bytes])) < SILENCE_RMS:
                    self.analysed_bytes = end_abs  # silence: nothing new to hear
                    return
            start_abs = self.dropped_bytes
            if self.window_s > 0 and trigger != "stop":
                start_abs = max(start_abs, end_abs - int(self.window_s * self.bps))
                start_abs -= start_abs % frame
            wav = to_wav(bytes(self.pcm[start_abs - self.dropped_bytes:end_abs - self.dropped_bytes]),
                         self.sample_rate, self.channels)
            t0 = time.time()
            try:
                out = await asyncio.to_thread(call_llm, wav, schema, self.instructions, self.model)
            except Exception as e:
                log.warning("generation failed (%s): %s", trigger, e)
                await self.send({"type": "error", "message": str(e)})
                return
            self.analysed_bytes = end_abs
            self.seq += 1
            await self.send({
                "type": "result", "seq": self.seq, "final": trigger == "stop", "trigger": trigger,
                "audio_start_s": round(start_abs / self.bps, 2), "audio_end_s": round(end_abs / self.bps, 2),
                "latency_ms": int((time.time() - t0) * 1000), "model": out["model"] or self.model, "data": out["data"],
            })

    async def ticker(self):
        while True:
            await asyncio.sleep(self.interval_s)
            await self.generate("interval")


async def handle(ws):
    s = Session(ws)
    ticker = None
    pending = set()  # in-flight `generate` requests, so audio keeps flowing while the model works
    log.info("client connected %s", ws.remote_address)
    try:
        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                if s.schema is None:
                    await s.send({"type": "error", "message": "send a start message with a schema before audio"})
                else:
                    s.add_audio(bytes(msg))
                continue
            try:
                m = json.loads(msg)
                kind = m.get("type")
            except (ValueError, AttributeError):
                await s.send({"type": "error", "message": "text frames must be JSON objects"})
                continue

            if kind == "start":
                if AUTH_TOKEN and not hmac.compare_digest(str(m.get("token", "")), AUTH_TOKEN):
                    await s.send({"type": "error", "message": "bad token"})
                    await ws.close(4401, "unauthorized")
                    return
                if not isinstance(m.get("schema"), dict):
                    await s.send({"type": "error", "message": "start needs a JSON schema object in 'schema'"})
                    continue
                if m.get("model", DEFAULT_MODEL) not in MODELS:
                    await s.send({"type": "error", "message": "model must be one of: " + ", ".join(MODELS)})
                    continue
                if m.get("encoding", "pcm_s16le") not in ("pcm_s16le", "mulaw"):
                    await s.send({"type": "error", "message": "encoding must be pcm_s16le or mulaw"})
                    continue
                try:
                    s.encoding = m.get("encoding", "pcm_s16le")
                    s.sample_rate = int(m.get("sample_rate", 8000 if s.encoding == "mulaw" else 16000))
                    s.channels = int(m.get("channels", 1))
                    s.interval_s = max(0.0, float(m.get("interval_s", 0)))
                    s.window_s = max(0.0, min(float(m.get("window_s", 0)), MAX_KEEP_S))
                    if s.sample_rate <= 0 or s.channels not in (1, 2):
                        raise ValueError("sample_rate must be positive and channels 1 or 2")
                except (TypeError, ValueError) as e:
                    await s.send({"type": "error", "message": "bad start settings: %s" % e})
                    continue
                s.schema = m["schema"]
                s.model = m.get("model", DEFAULT_MODEL)
                s.instructions = str(m.get("instructions") or "")
                if ticker:
                    ticker.cancel()
                ticker = asyncio.create_task(s.ticker()) if s.interval_s > 0 else None
                await s.send({"type": "ready", "model": s.model, "sample_rate": s.sample_rate,
                              "channels": s.channels, "encoding": s.encoding,
                              "interval_s": s.interval_s, "window_s": s.window_s, "max_keep_s": MAX_KEEP_S})
            elif s.schema is None:
                await s.send({"type": "error", "message": "send a start message with a schema first"})
            elif kind == "audio":
                try:
                    s.add_audio(base64.b64decode(m.get("data", "")))
                except (ValueError, TypeError):
                    await s.send({"type": "error", "message": "audio 'data' must be base64"})
            elif kind in ("generate", "flush"):
                one_off = m.get("schema") if isinstance(m.get("schema"), dict) else None
                task = asyncio.create_task(s.generate("generate", one_off))
                pending.add(task)
                task.add_done_callback(pending.discard)
            elif kind == "schema":
                if isinstance(m.get("schema"), dict):
                    s.schema = m["schema"]
                    if "instructions" in m:
                        s.instructions = str(m.get("instructions") or "")
                else:
                    await s.send({"type": "error", "message": "'schema' must be a JSON schema object"})
            elif kind == "reset":
                s.reset()
            elif kind == "stop":
                if ticker:
                    ticker.cancel()
                    ticker = None
                await s.generate("stop")
                await ws.close(1000, "done")
                return
            else:
                await s.send({"type": "error", "message": "unknown message type %r" % kind})
    except ConnectionClosed:
        pass
    finally:
        if ticker:
            ticker.cancel()
        for task in pending:
            task.cancel()
        log.info("client disconnected %s after %.1fs of audio, %d results",
                 ws.remote_address, s.total_bytes / s.bps, s.seq)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start_loop_watchdog()
    if not GATEWAY_KEY:
        log.warning("LLM_API_KEY is empty; calling %s without a bearer token", GATEWAY_URL)
    if not AUTH_TOKEN and HOST not in ("127.0.0.1", "localhost"):
        log.warning("WS_AUTH_TOKEN is not set; anyone who can reach %s:%s can use this server", HOST, PORT)
    async with serve(handle, HOST, PORT, max_size=8 * 1024 * 1024):
        log.info("listening on ws://%s:%s  default model=%s", HOST, PORT, DEFAULT_MODEL)
        for name, (url, _) in MODELS.items():
            log.info("  %s -> %s", name, url)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
