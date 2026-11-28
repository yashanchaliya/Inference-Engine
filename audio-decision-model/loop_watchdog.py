"""Event-loop watchdog: logs a warning, with the loop thread's stack, whenever the loop stalls.

A background thread pings the loop with call_soon_threadsafe. If the ping is not answered within
LOOP_LAG_WARN_MS, it snapshots the loop thread's stack (what is blocking it), waits for the loop to
recover, then logs how long the stall lasted and where it was.

  LOOP_LAG_WARN_MS   stall threshold in ms (default 50; 0 disables the watchdog)
"""
import asyncio
import logging
import os
import sys
import threading
import time
import traceback

log = logging.getLogger("loop-watchdog")

LAG_WARN_S = int(os.environ.get("LOOP_LAG_WARN_MS", "50")) / 1000
PING_EVERY_S = 0.1


def start_loop_watchdog():
    """Call from inside the running loop (e.g. first thing in main())."""
    if LAG_WARN_S <= 0:
        return
    loop = asyncio.get_running_loop()
    loop_tid = threading.get_ident()  # the loop's own thread, not assumed to be main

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
                log.warning("event loop stalled %.0f ms; it was in:\n%s",
                            (time.perf_counter() - t0) * 1000, stack)
            time.sleep(PING_EVERY_S)

    threading.Thread(target=watch, daemon=True, name="loop-watchdog").start()
    log.info("loop watchdog on (warn at %.0f ms)", LAG_WARN_S * 1000)
