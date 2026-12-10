#!/usr/bin/env python3
"""t_capacity.py: the forwarder's capacity rule against a stand-in metrics page (no GPU, no engine).

A small HTTP server plays the engine's /metrics page with a KV-cache usage this test sets; forwarder.py runs with
--capacity-guard in front of it. Checked in the slack block: the published cap (valid flag, share of time, usage), no
hold with reason "capacity" at the ceiling, and the rule switching itself off when the page stops giving the figure.
    python tools/t_capacity.py [PYTHON_WITH_AIOHTTP]
"""
import http.server
import os
import shutil
import subprocess
import sys
import threading
import time

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# forwarder.py and slackshm.py: one level up (the source tree) or in ../paod (a frozen copy next to paod-core)
FWD_DIR = next(d for d in (os.path.dirname(here), os.path.join(os.path.dirname(here), "paod"))
               if os.path.exists(os.path.join(d, "forwarder.py")))
sys.path.insert(0, FWD_DIR)
import slackshm                                  # noqa: E402

py = sys.argv[1] if len(sys.argv) > 1 else sys.executable
usage = {"v": 0.30, "ok": True}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics" and usage["ok"]:
            body = ("# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.\n"
                    "# TYPE vllm:kv_cache_usage_perc gauge\n"
                    f'vllm:kv_cache_usage_perc{{engine="0",model_name="host"}} {usage["v"]}\n').encode()
            self.send_response(200)
        else:
            body = b"nothing here\n"
            self.send_response(404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
d = f"/dev/shm/paod-captest-{os.getpid()}"
os.makedirs(d, exist_ok=True)
shm = os.path.join(d, "slack")
fw = subprocess.Popen([py, os.path.join(FWD_DIR, "forwarder.py"), "--listen", "127.0.0.1:0", "--upstream",
                       f"127.0.0.1:{port}", "--tier", "server", "--shm", shm, "--capacity-guard", "--kv-window", "1",
                       "--kv-period", "0.2", "--kv-stale", "1.5", "--kv-low", "0.5", "--kv-high", "0.75"],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
bad = 0


def look(what, want_flags, want_cap, want_bind=None):
    global bad
    f = slackshm.read_block(shm)["forwarder"]
    cap, kv = f["cap_duty_ppm"] / 1e6, f["kv_usage_ppm"] / 1e6
    ok = f["cap_flags"] == want_flags and abs(cap - want_cap) < 0.005 and (want_bind is None or f["bind_kind"] == want_bind)
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {what}: flags {f['cap_flags']}, cap {cap:.3f} (expected {want_cap:.3f}), usage {kv:.2f}, "
          f"hold {f['hold_us']} us, bind {f['bind_kind']}" + (f" (expected {want_bind})" if want_bind is not None else ""))


try:
    time.sleep(2.0)
    look("usage 0.30, below --kv-low", 1, 0.5)
    usage["v"] = 0.60
    time.sleep(1.6)
    look("usage 0.60, between the two", 1, 0.5 * (0.75 - 0.60) / 0.25)
    usage["v"] = 0.80
    time.sleep(0.6)
    look("usage 0.80, above --kv-high: no hold, reason capacity", 1, 0.0, 8)
    usage["v"] = 0.30
    time.sleep(0.5)
    look("usage back to 0.30, the peak of the last second still counts", 1, 0.0, 8)
    time.sleep(1.3)
    look("... and a second later it does not", 1, 0.5)
    usage["ok"] = False
    time.sleep(2.2)
    look("the page gives no figure any more: rule off", 0, 0.0)
finally:
    fw.terminate()
    try:
        fw.wait(timeout=10)
    except subprocess.TimeoutExpired:
        fw.kill()
    srv.shutdown()
    shutil.rmtree(d, ignore_errors=True)
print("PASS" if not bad else f"{bad} check(s) FAILED")
sys.exit(1 if bad else 0)
