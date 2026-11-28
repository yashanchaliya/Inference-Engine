"""Replay client for the streaming-decisions schema (Tazo's API or our gateway: same messages).

Streams a 16-bit mono WAV as live audio, commits ranges, prints every server message.

  python client.py call.wav --key $KEY                                  # manual mode, one commit at the end
  python client.py call.wav --key $KEY --commit-at 5 --commit-at 15     # commit [0,5 s) then [5,15 s) then the rest
  python client.py call.wav --key $KEY --mode interval --interval 3000  # decision.updated every 3 s, commit at end
  python client.py call.wav --key $TAZO_KEY --url wss://api.tazolabs.com/v1/decisions/stream --model tazo-large
"""
import argparse
import asyncio
import json
import time
import wave

from websockets.asyncio.client import connect


def show(t0, m):
    kind = m.get("type")
    if kind in ("decision.updated", "decision.finalized"):
        ans = {q: (a["choice"] + " %.2f" % a["confidence"] if a["type"] == "choice" else a["noul"])
               for q, a in m["answers"].items()}
        print("[%5.1fs] #%d %-18s %s audio %.1f-%.1fs  %dms  %s  %s" % (
            time.time() - t0, m["sequence"], kind, m["turn_id"], m.get("audio_start_ms", 0) / 1000,
            m["audio_end_ms"] / 1000, m["elapsed_ms"], m["model"], json.dumps(ans, ensure_ascii=False)), flush=True)
    else:
        print("[%5.1fs] %s" % (time.time() - t0, json.dumps(m, ensure_ascii=False)), flush=True)


async def run(a):
    with open(a.questions) as f:
        questions = json.load(f)
    w = wave.open(a.wav)
    if w.getsampwidth() != 2 or w.getnchannels() != 1:
        raise SystemExit("WAV must be 16-bit mono")
    rate, total = w.getframerate(), w.getnframes()
    start = {"type": "session.start", "authorization": "Bearer " + a.key, "model": a.model,
             "state": {"context": a.context}, "questions": questions,
             "input_audio": {"encoding": "pcm_s16le", "sample_rate_hz": rate, "channels": 1}}
    if a.mode == "manual":
        start.update(audio_scope="turn", evaluation_mode="manual")
    else:
        start.update(audio_scope=a.scope, evaluation_mode="interval", evaluation_interval_ms=a.interval)
    t0 = time.time()
    async with connect(a.url, max_size=None) as ws:
        await ws.send(json.dumps(start))
        ready = json.loads(await ws.recv())
        show(t0, ready)
        if ready.get("type") != "session.ready":
            return
        finals = asyncio.Queue()

        async def reader():
            async for msg in ws:
                m = json.loads(msg)
                show(t0, m)
                if m.get("type") in ("decision.finalized", "error"):
                    finals.put_nowait(m)

        rd = asyncio.create_task(reader())
        marks = sorted(int(s * rate) for s in a.commit_at if 0 < s * rate < total)
        sent, last_end, step = 0, 0, int(rate * 0.1)   # 100 ms frames
        while True:
            chunk = w.readframes(step)
            if not chunk:
                break
            await ws.send(chunk)
            sent += len(chunk) // 2
            while a.mode == "manual" and marks and sent >= marks[0]:
                end = marks.pop(0)
                await ws.send(json.dumps({"type": "input.commit", "audio_start_sample": last_end, "audio_end_sample": end}))
                last_end = end
            await asyncio.sleep(0.1 / a.speed)
        if a.mode == "manual":
            if sent > last_end:
                await ws.send(json.dumps({"type": "input.commit", "audio_start_sample": last_end, "audio_end_sample": sent}))
        else:
            await ws.send(json.dumps({"type": "input.commit"}))
            await finals.get()                       # wait for the turn's final decision before finishing
        await ws.send(json.dumps({"type": "input.finish"}))
        await rd


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--url", default="ws://127.0.0.1:8765/v1/decisions/stream")
    p.add_argument("--key", required=True, help="API key sent as session.start.authorization")
    p.add_argument("--model", default="google/gemini-3.8-flash")
    p.add_argument("--questions", default="questions.json")
    p.add_argument("--context", default="One side of a phone call: the customer only, telephone quality.")
    p.add_argument("--mode", choices=["manual", "interval"], default="manual")
    p.add_argument("--scope", choices=["chunk", "turn"], default="turn", help="interval mode only")
    p.add_argument("--interval", type=int, default=3000, help="interval mode: evaluation_interval_ms")
    p.add_argument("--commit-at", type=float, action="append", default=[],
                   help="manual mode: commit the audio since the previous commit at this second (repeatable)")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    asyncio.run(run(p.parse_args()))
