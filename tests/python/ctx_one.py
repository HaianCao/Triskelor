# One server at --max-ctx M: fill the context to ~M - 2500 tokens, then the same prompt twice:
# greedy without drafts (temp 0.6, top_k 1 > --mtp-temp 0.5), greedy with MTP drafts. 256 tokens
# each, tok/s after the first 1/16. Memory after each. argv: port pid M
import json, random, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:%s/v1/chat/completions" % sys.argv[1]
PID, M = sys.argv[2], int(sys.argv[3])
rng = random.Random(11)
CITIES = "Hanoi Hue Da-Nang Can-Tho Hai-Phong Vinh Nha-Trang Da-Lat Quy-Nhon Ca-Mau Lao-Cai Ha-Long".split()
GOODS = "rice coffee pepper cashew rubber tea shrimp timber cement steel textiles fertilizer".split()
RATIO = 2.545  # characters per token of this filler (measured: 107.9k chars -> 42.4k tokens)


def filler(n):
    out, chars = [], 0
    while chars < n * RATIO:
        s = "Record %d: %d tonnes of %s left %s for %s on day %d, priced at %d.%02d per unit, inspector %s noted grade %s." % (
            rng.randrange(10**6), rng.randrange(1, 5000), rng.choice(GOODS), rng.choice(CITIES), rng.choice(CITIES),
            rng.randrange(1, 366), rng.randrange(1, 900), rng.randrange(100), rng.choice(CITIES), rng.choice("ABCDE"))
        out.append(s)
        chars += len(s) + 1
    return "\n".join(out)


def mem():
    ps = ("$p=Get-Process -Id %s; $o=Get-CimInstance Win32_OperatingSystem; "
          "'{0:N2} {1:N2} {2:N2}' -f ($p.PrivateMemorySize64/1GB), ($p.PeakWorkingSet64/1GB), ($o.FreePhysicalMemory/1MB)") % PID
    return subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()


def ask(msgs, temp, top_k):
    body = {"model": "x", "messages": msgs, "temperature": temp, "max_tokens": 256, "cache_prompt": True, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if top_k:
        body["top_k"] = top_k
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=36000)
    stamps, usage = [], {}
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            if (c.get("delta") or {}).get("content"):
                stamps.append(time.time())
    n = usage.get("completion_tokens", len(stamps))
    k = len(stamps) // 16
    rate = (n - n // 16) / (stamps[-1] - stamps[k]) if len(stamps) > 20 else 0
    return usage.get("prompt_tokens", 0), n, (stamps[0] - t0) if stamps else 0, rate


base = mem()
msgs = [{"role": "user", "content": filler(M - 2500) + "\n\nList twenty of the records above that mention Hue, one per line, copying each record in full."}]
for mode, temp, top_k in (("plain", 0.6, 1), ("MTP", 0, 0)):
    pt, n, ttft, rate = ask(msgs, temp, top_k)
    m = mem()
    print("%4dk  %6d  %-5s  TTFT %7.1f s  %3d tokens  %6.2f tok/s  | private %s GB (start %s), peak WS %s GB, free %s GB"
          % (M // 1024, pt, mode, ttft, n, rate, m[0], base[0], m[1], m[2]), flush=True)
