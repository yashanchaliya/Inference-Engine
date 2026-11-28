"""Decision gateway: speaks the Tazo streaming-decisions WebSocket schema, answers with Gemini.

A client that works against  wss://api.tazolabs.com/v1/decisions/stream  works against this
server unchanged: same messages, same field names, same answer shapes. For every evaluation the
gateway cuts the requested audio, sends it to an OpenAI-compatible chat-completions endpoint
(Gemini 3.8 Flash on the LiveKit gateway by default) with a JSON schema built from the questions,
and replies with decision.updated / decision.finalized.

Protocol reference: https://docs.tazolabs.com/api-reference/streaming/decisions.md

Client -> server
  JSON   session.start   {authorization, model?, state, questions, input_audio?, evaluation_interval_ms?,
                          audio_scope?, evaluation_mode?}          (within 5 s of connecting)
  binary raw mono samples (pcm_s16le | mulaw | alaw), <= 200 ms per frame, only after session.ready
  JSON   session.update  {state, questions}
  JSON   input.commit    {}  (interval mode)   |   {audio_start_sample, audio_end_sample}  (manual mode)
  JSON   input.finish    {}
Server -> client
  session.ready, session.updated, decision.updated, decision.finalized, session.closed, error

Differences from Tazo a client can observe (documented, not hidden):
  * audio limits are ours, not Tazo's: the whole call is retained (AUDIO_RETENTION_MS, default 30 min), a turn has
    no length cap unless MAX_TURN_AUDIO_MS is set, and a frame may be up to MAX_FRAME_MS long (default 5 s).
    The same fields report them (session.ready.audio_retention_ms / max_turn_audio_ms / max_audio_message_bytes).
  * latency is seconds, so the effective evaluation interval is never below MIN_INTERVAL_MS
  * probabilities / confidence are the model's own estimate, not calibrated
  * error codes not named in Tazo's docs: unauthorized, invalid_request, evaluation_failed

Environment
  LLM_BASE_URL       upstream chat-completions base URL   (default https://agent-gateway.livekit.cloud/v1)
  LLM_API_KEY        upstream bearer token
  LLM_MODEL          default model                         (default google/gemini-3.8-flash)
  GATEWAY_MODELS     comma list of model names accepted    (default: LLM_MODEL)
  GATEWAY_API_KEYS   comma list of keys clients may send in session.start.authorization
                     (empty = accept any key; only sensible on localhost)
  WS_HOST / WS_PORT  default 0.0.0.0 / 8765
  LLM_TIMEOUT_S      default 45
  MIN_INTERVAL_MS    default 3000
  AUDIO_RETENTION_MS manual mode: how far back a commit may reach   (default 1800000 = 30 min)
  MAX_TURN_AUDIO_MS  interval + turn scope: longest turn, 0 = no cap (default 0)
  MAX_FRAME_MS       longest audio frame accepted                    (default 5000)

Langfuse (optional). With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, every evaluation is one
generation named "audio_decision": the prompt and the exact audio judged as input, the answers as
output, model, token usage and latency. A client may put "conversation_id" (and "agent_id") beside
"context" in `state`; they become the trace's session and user, so the trace sits with the call's
own traces, and they are not shown to the model.
  LANGFUSE_HOST            default https://us.cloud.langfuse.com
  LANGFUSE_ATTACH_AUDIO    "false" keeps the audio out of the trace (default true)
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
import secrets
import time
import urllib.error
import urllib.request
import wave

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from loop_watchdog import start_loop_watchdog

try:  # tracing is optional: without the library or its keys the gateway runs exactly as before
    from langfuse import Langfuse, LangfuseMedia, propagate_attributes
except ImportError:
    Langfuse = None

UPSTREAM_URL = os.environ.get("LLM_BASE_URL", "https://agent-gateway.livekit.cloud/v1").rstrip("/")
UPSTREAM_KEY = os.environ.get("LLM_API_KEY", "")
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "google/gemini-3.8-flash")
MODELS = {m.strip() for m in os.environ.get("GATEWAY_MODELS", DEFAULT_MODEL).split(",") if m.strip()}
API_KEYS = [k.strip() for k in os.environ.get("GATEWAY_API_KEYS", "").split(",") if k.strip()]
HOST = os.environ.get("WS_HOST", "0.0.0.0")
PORT = int(os.environ.get("WS_PORT", "8765"))
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "45"))
MIN_INTERVAL_MS = int(os.environ.get("MIN_INTERVAL_MS", "3000"))

PATH = "/v1/decisions/stream"
START_DEADLINE_S = 5
MAX_QUESTIONS = 10
AUDIO_RETENTION_MS = int(os.environ.get("AUDIO_RETENTION_MS", "1800000"))  # manual mode: reach of a commit range
MAX_TURN_AUDIO_MS = int(os.environ.get("MAX_TURN_AUDIO_MS", "0")) or None    # turn scope: None = no cap
MAX_FRAME_MS = int(os.environ.get("MAX_FRAME_MS", "5000"))
LANGFUSE_ATTACH_AUDIO = os.environ.get("LANGFUSE_ATTACH_AUDIO", "true").strip().lower() != "false"
TRACE_KEYS = ("conversation_id", "agent_id")   # carried in `state` for tracing, never shown to the model
TRACER = None                                   # set in main() when Langfuse keys are present
MAX_TEXT_CHARS = 20000         # state + questions, serialized

log = logging.getLogger("decision-gateway")


# ---------- audio ----------------------------------------------------------------------------------------------------

def _ulaw_table():
    out = []
    for byte in range(256):
        u = ~byte & 0xFF
        t = ((u & 0x0F) << 3) + 0x84
        t <<= (u & 0x70) >> 4
        out.append((0x84 - t) if (u & 0x80) else (t - 0x84))
    return out


def _alaw_table():
    out = []
    for byte in range(256):
        a = byte ^ 0x55
        t = (a & 0x0F) << 4
        seg = (a & 0x70) >> 4
        if seg == 0:
            t += 8
        elif seg == 1:
            t += 0x108
        else:
            t = (t + 0x108) << (seg - 1)
        out.append(t if (a & 0x80) else -t)
    return out


G711 = {"mulaw": _ulaw_table(), "alaw": _alaw_table()}


def to_pcm16(data: bytes, encoding: str) -> bytes:
    if encoding == "pcm_s16le":
        return data
    table = G711[encoding]
    return array.array("h", (table[b] for b in data)).tobytes()


def to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ---------- questions -> prompt + schema -> answers ----------------------------------------------------------------

def text_of(v) -> str:
    """state / instructions / criteria values may be a string, an object or a list of strings."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "\n".join(str(x) for x in v)
    return json.dumps(v, ensure_ascii=False)


def validate_questions(q):
    """Returns an error message, or None when the questions map is valid."""
    if not isinstance(q, dict) or not q:
        return "questions must be an object with at least one question"
    if len(q) > MAX_QUESTIONS:
        return "at most %d questions are supported" % MAX_QUESTIONS
    for qid, item in q.items():
        if not isinstance(item, dict) or item.get("type") not in ("choice", "noul"):
            return "question %r needs type 'choice' or 'noul'" % qid
        extra = set(item) - {"type", "instructions", "criteria"}
        if extra:
            return "question %r has unknown fields: %s" % (qid, ", ".join(sorted(extra)))
        if not isinstance(item.get("instructions"), (str, dict, list)) or not item.get("instructions"):
            return "question %r needs instructions" % qid
        crit = item.get("criteria")
        if item["type"] == "choice":
            if not isinstance(crit, dict) or not 2 <= len(crit) <= 255:
                return "choice question %r needs criteria with 2 to 255 options" % qid
        elif crit is not None and not isinstance(crit, dict):
            return "noul question %r: criteria must be an object or null" % qid
    return None


def build_request(state, questions):
    lines = [
        "You are an audio decision model. Listen to the audio and answer every question from what you HEAR "
        "(voice, tone, pace, sound quality) as well as what is said, as each question's instructions direct.",
        "For a choice question: pick exactly one option id, and give a probability for every option; "
        "the probabilities must sum to 1 and must reflect how sure the audio really makes you.",
        "For a noul question: give one number from 0 to 1 saying how true the statement is for this audio.",
        "Reply with only the JSON object.",
    ]
    if isinstance(state, dict):
        state = {k: v for k, v in state.items() if k not in TRACE_KEYS}
        state = state["context"] if set(state) == {"context"} else (state or "")
    ctx = text_of(state)
    if ctx:
        lines += ["", "Context:", ctx]
    props = {}
    lines += ["", "Questions:"]
    for qid, q in questions.items():
        lines.append("- id %s (%s): %s" % (json.dumps(qid), q["type"], text_of(q["instructions"])))
        crit = q.get("criteria") or {}
        for opt, desc in crit.items():
            lines.append("    %s %s%s" % ("option" if q["type"] == "choice" else "criterion",
                                         json.dumps(opt), (": " + text_of(desc)) if desc else ""))
        if q["type"] == "choice":
            opts = list(crit)
            props[qid] = {
                "type": "object",
                "properties": {
                    "choice": {"type": "string", "enum": opts},
                    "probabilities": {"type": "object", "properties": {o: {"type": "number"} for o in opts},
                                      "required": opts, "additionalProperties": False},
                },
                "required": ["choice", "probabilities"], "additionalProperties": False,
            }
        else:
            props[qid] = {"type": "number"}
    schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return "\n".join(lines), schema


def normalise(raw, questions):
    answers = {}
    for qid, q in questions.items():
        v = raw.get(qid) if isinstance(raw, dict) else None
        if q["type"] == "noul":
            try:
                n = float(v)
            except (TypeError, ValueError):
                raise ValueError("no number returned for %r" % qid)
            answers[qid] = {"type": "noul", "noul": round(min(1.0, max(0.0, n)), 4)}
            continue
        opts = list(q["criteria"])
        v = v if isinstance(v, dict) else {}
        probs = {}
        for o in opts:
            try:
                probs[o] = max(0.0, float((v.get("probabilities") or {}).get(o, 0)))
            except (TypeError, ValueError):
                probs[o] = 0.0
        choice = v.get("choice") if v.get("choice") in opts else None
        total = sum(probs.values())
        if total <= 0:
            if choice is None:
                raise ValueError("no usable answer returned for %r" % qid)
            probs = {o: (1.0 if o == choice else 0.0) for o in opts}
            total = 1.0
        probs = {o: round(p / total, 4) for o, p in probs.items()}
        if choice is None:
            choice = max(opts, key=lambda o: probs[o])
        answers[qid] = {"type": "choice", "choice": choice, "probabilities": probs, "confidence": probs[choice]}
    return answers


def call_model(model, wav, state, questions, trace=None):
    """Blocking model call, traced to Langfuse when tracing is on. Returns what call_upstream returns."""
    if TRACER is None or trace is None:
        return call_upstream(model, wav, state, questions)
    prompt, _ = build_request(state, questions)
    traced_input = {"prompt": prompt, "questions": questions}
    if LANGFUSE_ATTACH_AUDIO:
        traced_input["audio"] = LangfuseMedia(content_bytes=wav, content_type="audio/wav")
    with propagate_attributes(session_id=trace["session_id"], user_id=trace.get("user_id"),
                              trace_name="audio_decision", tags=["audio-decision-gateway"]):
        with TRACER.start_as_current_observation(name="audio_decision", as_type="generation", model=model,
                                                 input=traced_input, metadata=trace["metadata"]) as generation:
            try:
                answers, served, tokens_in, tokens_out = call_upstream(model, wav, state, questions)
            except Exception as e:
                generation.update(level="ERROR", status_message=str(e)[:300])
                raise
            usage = {k: v for k, v in (("input", tokens_in), ("output", tokens_out)) if isinstance(v, int)}
            generation.update(output=answers, model=served, usage_details=usage or None)
            return answers, served, tokens_in, tokens_out


def call_upstream(model, wav, state, questions):
    """Blocking upstream call. Returns (answers, served_model, input_tokens, output_tokens)."""
    prompt, schema = build_request(state, questions)
    body = {
        "model": model, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}},
        ]}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "decisions", "strict": True, "schema": schema}},
    }
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_KEY:
        headers["Authorization"] = "Bearer " + UPSTREAM_KEY
    req = urllib.request.Request(UPSTREAM_URL + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    last = "no attempt made"
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
                d = json.load(r)
            text = (d["choices"][0]["message"].get("content") or "").strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
            usage = d.get("usage") or {}
            return (normalise(json.loads(text), questions), d.get("model") or model,
                    usage.get("prompt_tokens"), usage.get("completion_tokens"))
        except urllib.error.HTTPError as e:
            last = "upstream HTTP %s: %s" % (e.code, e.read()[:200].decode("utf-8", "replace"))
            if e.code < 500 and e.code != 429:
                break
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e)
        time.sleep(0.4)
    raise RuntimeError(last)


# ---------- session ----------------------------------------------------------------------------------------------------

class Fatal(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class Session:
    def __init__(self, ws):
        self.ws = ws
        self.id = "ses_" + secrets.token_hex(8)
        self.seq = 0
        self.model = DEFAULT_MODEL
        self.state = ""
        self.questions = {}
        self.config_revision = 1
        self.encoding, self.rate = "pcm_s16le", 16000
        self.mode, self.scope, self.interval_ms = "interval", "chunk", 1000
        self.pcm = bytearray()       # PCM16 at self.rate
        self.base = 0                # absolute sample index of pcm[0]
        self.received = 0            # absolute samples received on this connection
        self.turn = 1
        self.turn_start = 0          # absolute sample where the current turn began
        self.last_eval_end = 0       # chunk scope: end of the previous evaluation
        self.committed_end = 0       # manual mode: end of the last committed range
        self.finalizing = False
        self.work = asyncio.Queue()  # manual commits, processed in order
        self.eval_lock = asyncio.Lock()

    async def send(self, obj):
        self.seq += 1
        obj = dict(obj, session_id=self.id, sequence=self.seq)
        await self.ws.send(json.dumps(obj, ensure_ascii=False))

    async def error(self, code, message, fatal=False):
        self.seq += 1
        await self.ws.send(json.dumps({"type": "error", "session_id": self.id, "sequence": self.seq,
                                       "error": {"code": code, "message": message}, "fatal": fatal}))

    @property
    def frame_cap(self):  # longest audio frame accepted, in bytes of source audio
        return int(self.rate * MAX_FRAME_MS / 1000) * (2 if self.encoding == "pcm_s16le" else 1)

    def trim(self):
        if self.mode == "manual":
            keep_from = self.received - int(self.rate * AUDIO_RETENTION_MS / 1000)
        else:
            keep_from = min(self.turn_start, self.last_eval_end if self.scope == "chunk" else self.turn_start)
        drop = max(0, keep_from - self.base)
        if drop:
            del self.pcm[:drop * 2]
            self.base += drop

    def cut(self, start, end):
        return bytes(self.pcm[(start - self.base) * 2:(end - self.base) * 2])

    async def evaluate(self, start, end, final, manual_range=False):
        """One upstream call for samples [start, end). Sends decision.updated / decision.finalized."""
        async with self.eval_lock:
            state, questions, rev, turn = self.state, dict(self.questions), self.config_revision, self.turn
            wav = to_wav(self.cut(start, end), self.rate)
            ids = state if isinstance(state, dict) else {}
            trace = {
                "session_id": str(ids.get("conversation_id") or self.id),
                "user_id": str(ids["agent_id"]) if ids.get("agent_id") else None,
                "metadata": {"gateway_session": self.id, "turn": turn, "final": final, "config_revision": rev,
                             "start_sample": start, "end_sample": end, "sample_rate_hz": self.rate,
                             "audio_seconds": round((end - start) / self.rate, 3), "client_encoding": self.encoding,
                             "evaluation_mode": self.mode, "audio_scope": self.scope},
            }
            t0 = time.time()
            try:
                answers, served, tin, tout = await asyncio.to_thread(call_model, self.model, wav, state, questions, trace)
            except Exception as e:
                log.warning("%s evaluation failed: %s", self.id, e)
                await self.error("evaluation_failed", str(e)[:300])
                return False
            event = {
                "type": "decision.finalized" if final else "decision.updated",
                "turn_id": "turn_%d" % turn, "config_revision": rev,
                "id": "dec_" + secrets.token_hex(8), "model": served,
                "audio_start_ms": round(start * 1000 / self.rate, 1), "audio_end_ms": round(end * 1000 / self.rate, 1),
                "answers": answers,
                "usage": {"audio_seconds": round((end - start) / self.rate, 3), "input_tokens": tin, "output_tokens": tout},
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
            if manual_range:
                event["input_audio_range"] = {"start_sample": start, "end_sample": end, "sample_rate_hz": self.rate}
            await self.send(event)
            return True

    # interval mode: periodic decision.updated while audio arrives
    async def ticker(self):
        while True:
            await asyncio.sleep(self.interval_ms / 1000)
            if self.finalizing or self.eval_lock.locked():
                continue
            end = self.received
            start = self.turn_start if self.scope == "turn" else max(self.last_eval_end, self.turn_start)
            if end - start < int(self.rate * 0.25):
                continue
            if await self.evaluate(start, end, final=False) and self.scope == "chunk":
                self.last_eval_end = end
                self.trim()

    # manual mode: committed ranges are answered one at a time, in order
    async def worker(self):
        while True:
            start, end = await self.work.get()
            await self.evaluate(start, end, final=True, manual_range=True)
            self.turn += 1
            self.work.task_done()


def parse_start(s, m):
    if m.get("type") != "session.start":
        raise Fatal("invalid_request", "the first message must be session.start")
    extra = set(m) - {"type", "authorization", "model", "state", "questions", "input_audio",
                      "evaluation_interval_ms", "audio_scope", "evaluation_mode"}
    if extra:
        raise Fatal("invalid_request", "unknown fields in session.start: " + ", ".join(sorted(extra)))
    auth = str(m.get("authorization") or "")
    key = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not key or (API_KEYS and not any(hmac.compare_digest(key, k) for k in API_KEYS)):
        raise Fatal("unauthorized", "missing or invalid authorization")
    s.model = m.get("model") or DEFAULT_MODEL
    if s.model not in MODELS:
        raise Fatal("model_unavailable", "model %r is not available on this gateway" % s.model)
    if "state" not in m or not isinstance(m["state"], (str, dict, list)):
        raise Fatal("invalid_request", "state is required (string, object or array of strings)")
    err = validate_questions(m.get("questions"))
    if err:
        raise Fatal("invalid_request", err)
    if len(json.dumps(m["state"])) + len(json.dumps(m["questions"])) > MAX_TEXT_CHARS:
        raise Fatal("request_text_too_long", "state and questions exceed %d characters" % MAX_TEXT_CHARS)
    s.state, s.questions = m["state"], m["questions"]
    ia = m.get("input_audio") or {}
    s.encoding = ia.get("encoding", "pcm_s16le")
    s.rate = ia.get("sample_rate_hz", 16000)
    if (s.encoding not in ("pcm_s16le", "mulaw", "alaw") or not isinstance(s.rate, int) or not 8000 <= s.rate <= 48000
            or ia.get("channels", 1) != 1 or (s.encoding != "pcm_s16le" and s.rate != 8000)):
        raise Fatal("unsupported_audio_format", "need mono pcm_s16le at 8000-48000 Hz, or mulaw/alaw at 8000 Hz")
    s.mode = m.get("evaluation_mode", "interval")
    s.scope = m.get("audio_scope", "chunk")
    iv = m.get("evaluation_interval_ms")
    if s.mode not in ("interval", "manual") or s.scope not in ("chunk", "turn"):
        raise Fatal("invalid_request", "evaluation_mode must be interval|manual and audio_scope chunk|turn")
    if s.mode == "manual":
        if s.scope != "turn" or iv is not None:
            raise Fatal("invalid_request", "manual mode requires audio_scope 'turn' and no evaluation_interval_ms")
        s.interval_ms = None
    else:
        if iv is not None and (not isinstance(iv, int) or not 250 <= iv <= 30000):
            raise Fatal("invalid_request", "evaluation_interval_ms must be an integer from 250 to 30000")
        s.interval_ms = max(MIN_INTERVAL_MS, iv or 1000)


async def handle(ws):
    s = Session(ws)
    tasks = []
    try:
        if ws.request.path.split("?")[0].rstrip("/") != PATH:
            await ws.close(1008, "use " + PATH)
            return
        try:
            first = await asyncio.wait_for(ws.recv(), START_DEADLINE_S)
            m = json.loads(first) if isinstance(first, str) else None
            if not isinstance(m, dict):
                raise Fatal("invalid_request", "the first message must be a session.start JSON object")
            parse_start(s, m)
        except asyncio.TimeoutError:
            await s.error("invalid_request", "session.start not received within %d s" % START_DEADLINE_S, fatal=True)
            await ws.close(1008, "no session.start")
            return
        except ValueError:
            await s.error("invalid_request", "session.start is not valid JSON", fatal=True)
            await ws.close(1008, "bad session.start")
            return
        except Fatal as f:
            await s.error(f.code, f.message, fatal=True)
            await ws.close(1008, f.code)
            return

        ready = {"type": "session.ready", "model": s.model, "config_revision": s.config_revision,
                 "input_audio": {"encoding": s.encoding, "sample_rate_hz": s.rate, "channels": 1},
                 "evaluation_interval_ms": s.interval_ms,
                 "max_turn_audio_ms": MAX_TURN_AUDIO_MS if (s.scope == "turn" and s.mode == "interval") else None,
                 "max_audio_message_bytes": s.frame_cap, "audio_scope": s.scope, "evaluation_mode": s.mode}
        if s.mode == "manual":
            ready["audio_retention_ms"] = AUDIO_RETENTION_MS
        await s.send(ready)
        log.info("%s ready model=%s mode=%s scope=%s %s@%d questions=%s", s.id, s.model, s.mode, s.scope,
                 s.encoding, s.rate, list(s.questions))
        tasks.append(asyncio.create_task(s.worker() if s.mode == "manual" else s.ticker()))

        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                if not msg or len(msg) > s.frame_cap or (s.encoding == "pcm_s16le" and len(msg) % 2):
                    await s.error("invalid_request", "audio frame must be 1 to %d bytes of complete samples" % s.frame_cap)
                    continue
                pcm = to_pcm16(bytes(msg), s.encoding)
                s.pcm.extend(pcm)
                s.received += len(pcm) // 2
                if MAX_TURN_AUDIO_MS and s.mode == "interval" and s.scope == "turn" and \
                        (s.received - s.turn_start) * 1000 / s.rate > MAX_TURN_AUDIO_MS:
                    raise Fatal("turn_too_long", "The turn exceeds its audio limit; commit before sending more.")
                s.trim()
                continue
            try:
                m = json.loads(msg)
                kind = m.get("type")
            except (ValueError, AttributeError):
                await s.error("invalid_request", "text frames must be JSON objects")
                continue

            if kind == "session.update":
                err = None if isinstance(m.get("state"), (str, dict, list)) else "state is required"
                err = err or validate_questions(m.get("questions"))
                if not err and len(json.dumps(m["state"])) + len(json.dumps(m["questions"])) > MAX_TEXT_CHARS:
                    await s.error("request_text_too_long", "state and questions exceed %d characters" % MAX_TEXT_CHARS)
                    continue
                if err:
                    await s.error("invalid_request", err)
                    continue
                s.state, s.questions = m["state"], m["questions"]
                s.config_revision += 1
                await s.send({"type": "session.updated", "config_revision": s.config_revision})

            elif kind == "input.commit":
                a, b = m.get("audio_start_sample"), m.get("audio_end_sample")
                if s.mode == "manual":
                    if not isinstance(a, int) or not isinstance(b, int) or isinstance(a, bool) or a < 0 or b <= a:
                        await s.error("invalid_request", "manual mode needs audio_start_sample < audio_end_sample")
                    elif b > s.received:
                        await s.error("audio_range_not_received", "audio up to sample %d has not been received "
                                      "(received %d)" % (b, s.received))
                    elif a < s.committed_end:
                        await s.error("invalid_request", "ranges must be ordered and non-overlapping; the previous "
                                      "range ended at sample %d" % s.committed_end)
                    elif a < s.base:
                        await s.error("audio_range_expired", "audio before sample %d is no longer retained" % s.base)
                    else:
                        s.committed_end = b
                        s.work.put_nowait((a, b))
                elif a is not None or b is not None:
                    await s.error("invalid_request", "interval mode rejects sample bounds")
                elif s.finalizing:
                    await s.error("turn_finalizing", "a final decision is pending; retry after it arrives")
                else:
                    start = s.turn_start if s.scope == "turn" else max(s.last_eval_end, s.turn_start)
                    end = s.received
                    if end <= start:
                        await s.error("invalid_request", "no new audio to commit")
                        continue
                    s.finalizing = True

                    async def finish_turn(start=start, end=end):
                        try:
                            await s.evaluate(start, end, final=True)
                        finally:
                            s.turn += 1
                            s.turn_start = s.last_eval_end = end
                            s.finalizing = False
                            s.trim()
                    tasks.append(asyncio.create_task(finish_turn()))

            elif kind == "input.finish":
                if s.mode == "manual":
                    await s.work.join()
                else:
                    for t in tasks[1:]:
                        await asyncio.gather(t, return_exceptions=True)
                    async with s.eval_lock:
                        pass
                await s.send({"type": "session.closed"})
                await ws.close(1000, "finished")
                return
            else:
                await s.error("invalid_request", "unknown message type %r" % kind)
    except Fatal as f:
        try:
            await s.error(f.code, f.message, fatal=True)
            await ws.close(1008, f.code)
        except ConnectionClosed:
            pass
    except ConnectionClosed:
        pass
    finally:
        for t in tasks:
            t.cancel()
        log.info("%s closed after %.1f s of audio, %d messages sent", s.id, s.received / max(1, s.rate), s.seq)


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start_loop_watchdog()
    if not UPSTREAM_KEY:
        log.warning("LLM_API_KEY is empty; upstream calls will carry no bearer token")
    if not API_KEYS:
        log.warning("GATEWAY_API_KEYS is empty; any bearer key is accepted")
    global TRACER
    if Langfuse is not None and os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        TRACER = Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"], secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                          host=os.environ.get("LANGFUSE_HOST", "https://us.cloud.langfuse.com"))
        log.info("Langfuse tracing on (audio attached: %s)", LANGFUSE_ATTACH_AUDIO)
    else:
        log.info("Langfuse tracing off (library or keys missing)")
    async with serve(handle, HOST, PORT, max_size=4 * 1024 * 1024):
        log.info("decision gateway on ws://%s:%s%s  models=%s  upstream=%s", HOST, PORT, PATH, sorted(MODELS), UPSTREAM_URL)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
