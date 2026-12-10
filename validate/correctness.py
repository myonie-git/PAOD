#!/usr/bin/env python3
"""Correctness of the forwarder against a live engine (temperature 0).

For each prompt and each of {completions, chat} x {stream, non-stream}: send direct (A), through the
forwarder (B), direct again (A2). Compare text and token counts B vs A (A vs A2 shows the engine's
own determinism). With --tee-dir (the forwarder's --tee-dir), also compare the bytes the client got
from the forwarder with the bytes the forwarder got from the engine, for every request it carried.
Then pass-through checks (other paths, error statuses) and client-disconnect propagation.

  correctness.py --direct http://127.0.0.1:8261 --fwd http://127.0.0.1:8262 --data DIR --tee-dir DIR --out x.json
"""
import argparse
import http.client
import json
import os
import socket
import time
import urllib.parse


def raw_request(base, method, path, body=None, headers=None, stream_cb=None):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=300)
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    chunks = []
    while True:
        d = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
        if not d:
            break
        chunks.append(d)
    c.close()
    return r.status, dict(r.getheaders()), b"".join(chunks)


def parse_stream(raw, chat):
    text, n_chunks, usage, finish, n_role = [], 0, None, None, 0
    for line in raw.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        p = line[5:].strip()
        if p == b"[DONE]":
            continue
        d = json.loads(p)
        if d.get("usage"):
            usage = d["usage"].get("completion_tokens")
        for c in d.get("choices") or []:
            if chat:
                delta = c.get("delta") or {}
                if "role" in delta and not delta.get("content") and not c.get("finish_reason"):
                    n_role += 1
                    continue
                text.append(delta.get("content") or "")
            else:
                text.append(c.get("text") or "")
            n_chunks += 1
            finish = c.get("finish_reason") or finish
    return {"text": "".join(text), "n_chunks": n_chunks, "usage": usage, "finish": finish, "n_role": n_role}


def parse_plain(raw, chat):
    d = json.loads(raw)
    c = d["choices"][0]
    return {"text": c["message"]["content"] if chat else c["text"], "usage": d["usage"]["completion_tokens"],
            "finish": c.get("finish_reason")}


def metric_running(base):
    _, _, b = raw_request(base, "GET", "/metrics")
    run = wait = 0.0
    for line in b.decode().splitlines():
        if line.startswith("vllm:num_requests_running"):
            run += float(line.split()[-1])
        elif line.startswith("vllm:num_requests_waiting"):
            wait += float(line.split()[-1])
    return run, wait


def disconnect_test(base, direct, prompt, max_tokens, read_chunks, label):
    """Open a streaming request, read `read_chunks` SSE data lines (0 = none), close the socket; time until
    the engine reports no running/waiting request."""
    u = urllib.parse.urlparse(base)
    body = json.dumps({"model": "host", "prompt": prompt, "max_tokens": max_tokens, "ignore_eos": True,
                       "temperature": 0.0, "stream": True}).encode()
    s = socket.create_connection((u.hostname, u.port))
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: "
              + str(len(body)).encode() + b"\r\n\r\n" + body)
    got = b""
    t0 = time.time()
    if read_chunks:
        while got.count(b"data:") < read_chunks and time.time() - t0 < 60:
            got += s.recv(65536)
    else:
        time.sleep(0.05)
    running_before = metric_running(direct)
    s.close()
    t_close = time.time()
    while time.time() - t_close < 30:
        r, w = metric_running(direct)
        if r == 0 and w == 0:
            break
        time.sleep(0.05)
    return {"label": label, "via": base, "chunks_read": got.count(b"data:"), "engine_before_close": running_before,
            "engine_idle_after_s": round(time.time() - t_close, 3), "engine_after": metric_running(direct)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", required=True)
    ap.add_argument("--fwd", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tee-dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(os.path.join(a.data, "prompts-first.jsonl"))]
    sel = [p for p in prompts if 20 <= p["in_len"] <= 800][:a.n]
    res = {"cases": [], "passthrough": [], "disconnect": [], "tee": None}
    fwd_seq = []                                    # (kind, client bytes) for every request sent to the forwarder

    def fwd(method, path, body=None, headers=None):
        st, h, b = raw_request(a.fwd, method, path, body, headers)
        fwd_seq.append({"path": path, "status": st, "bytes": b})
        return st, h, b

    for i, p in enumerate(sel):
        for ep in ("/v1/completions", "/v1/chat/completions"):
            chat = ep.endswith("chat/completions")
            for stream in (True, False):
                body = {"model": "host", "max_tokens": min(a.max_tokens, p["out_len"]), "temperature": 0.0,
                        "stream": stream}
                if stream:
                    body["stream_options"] = {"include_usage": True}
                if chat:
                    body["messages"] = [{"role": "user", "content": p["prompt"]}]
                else:
                    body["prompt"] = p["prompt"]
                bb = json.dumps(body).encode()
                parse = parse_stream if stream else parse_plain
                sa, _, ra = raw_request(a.direct, "POST", ep, bb)
                sb, hb, rb = fwd("POST", ep, bb)
                sa2, _, ra2 = raw_request(a.direct, "POST", ep, bb)
                A, B, A2 = parse(ra, chat), parse(rb, chat), parse(ra2, chat)
                res["cases"].append({
                    "i": i, "ep": ep, "stream": stream, "status": [sa, sb, sa2],
                    "text_eq": A["text"] == B["text"], "tokens_eq": A["usage"] == B["usage"],
                    "chunks_eq": A.get("n_chunks") == B.get("n_chunks"), "engine_det": A["text"] == A2["text"],
                    "usage": [A["usage"], B["usage"], A2["usage"]], "chunks": [A.get("n_chunks"), B.get("n_chunks")],
                    "n_role": B.get("n_role"), "ctype": hb.get("content-type")})
    # pass-through checks: other paths and error statuses
    checks = [("GET", "/health", None), ("GET", "/v1/models", None), ("GET", "/metrics", None),
              ("GET", "/no/such/path", None), ("POST", "/v1/completions", b"{not json"),
              ("POST", "/v1/completions", json.dumps({"model": "host", "prompt": "hi", "max_tokens": 100000}).encode()),
              ("POST", "/v1/completions", json.dumps({"model": "nope", "prompt": "hi", "max_tokens": 4}).encode()),
              ("GET", "/v1/completions?x=1&y=%20z", None)]
    for m, path, body in checks:
        sa, ha, ra = raw_request(a.direct, m, path, body)
        sb, hb, rb = fwd(m, path, body)
        row = {"method": m, "path": path, "status": [sa, sb], "status_eq": sa == sb, "body_eq": ra == rb,
               "ctype": [ha.get("content-type"), hb.get("content-type")], "len": [len(ra), len(rb)]}
        if path == "/v1/models":                        # 'created' is the time of the call
            ja, jb = json.loads(ra), json.loads(rb)
            for j in (ja, jb):
                for d in j.get("data", []):
                    d.pop("created", None)
            row["body_eq_wo_created"] = ja == jb
        if not row["body_eq"]:
            row["bodies"] = [ra[:300].decode(errors="replace"), rb[:300].decode(errors="replace")]
        res["passthrough"].append(row)
    # tee: client bytes == upstream bytes, request by request
    if a.tee_dir:
        n_eq, bad = 0, []
        for k, rec in enumerate(fwd_seq, 1):
            path = os.path.join(a.tee_dir, f"{k:05d}.bin")
            if not os.path.exists(path):
                bad.append({"k": k, "path": rec["path"], "why": "no tee file"})
                continue
            up = open(path, "rb").read()
            meta = json.load(open(os.path.join(a.tee_dir, f"{k:05d}.json")))
            if up == rec["bytes"] and meta["status"] == rec["status"]:
                n_eq += 1
            else:
                bad.append({"k": k, "path": rec["path"], "len": [len(up), len(rec["bytes"])],
                            "status": [meta["status"], rec["status"]]})
        res["tee"] = {"n": len(fwd_seq), "identical": n_eq, "bad": bad}
    # disconnect propagation (long generations; engine must go idle after the client closes)
    lp = max((p for p in prompts if p["in_len"] < 5000), key=lambda p: p["in_len"])
    for base in (a.direct, a.fwd):
        res["disconnect"].append(disconnect_test(base, a.direct, "Tell me a long story.", 3000, 5, "mid-stream"))
        res["disconnect"].append(disconnect_test(base, a.direct, lp["prompt"], 8000 - lp["in_len"], 0,
                                                 f"before first token (prompt {lp['in_len']} tokens)"))
    c = res["cases"]
    res["summary"] = {
        "n_cases": len(c), "text_eq": sum(x["text_eq"] for x in c), "tokens_eq": sum(x["tokens_eq"] for x in c),
        "chunks_eq_stream": sum(x["chunks_eq"] for x in c if x["stream"]), "n_stream": sum(x["stream"] for x in c),
        "engine_det": sum(x["engine_det"] for x in c),
        "passthrough_status_eq": sum(x["status_eq"] for x in res["passthrough"]),
        "passthrough_body_eq": sum(x["body_eq"] for x in res["passthrough"]), "n_passthrough": len(res["passthrough"]),
        "tee": None if res["tee"] is None else {k: v for k, v in res["tee"].items() if k != "bad"},
        "disconnect": res["disconnect"]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
