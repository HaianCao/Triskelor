r"""server_check.py - exercise a running `triskelor --serve` like an OpenAI client would (urllib only).

  build\triskelor.exe <model.myllm> --serve --npu build\ffn [--mtp]
  python tests/python/server_check.py [http://127.0.0.1:8000/v1] [image.jpg]

Checks: /models; a plain reply (reasoning_content + content); streaming (SSE deltas, usage); a
second turn that reuses the state (cached_tokens); tools: a tool call, then its result sent back;
an image as a data: URL; errors (400s); two requests at once (the queue).
"""

import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # replies are in any script

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1"
IMAGE = sys.argv[2] if len(sys.argv) > 2 else r"C:\Windows\Web\Screen\img103.jpg"


def post(body, stream=False):
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    if not stream:
        return r.status, json.loads(r.read())
    events = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: "):
            events.append(line[6:])
    return r.status, events


def collect(events):
    reasoning, content, calls, finish, usage = "", "", [], None, None
    assert events[-1] == "[DONE]", events[-3:]
    for e in events[:-1]:
        c = json.loads(e)
        if c.get("usage"):
            usage = c["usage"]
        for ch in c["choices"]:
            d = ch["delta"]
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            calls += d.get("tool_calls") or []
            finish = ch["finish_reason"] or finish
    return reasoning, content, calls, finish, usage


def show(title, msg, usage, t):
    r = (msg.get("reasoning_content") or "").strip().replace("\n", " ")
    print(f"--- {title} ({t:.1f} s, usage {usage})")
    if r:
        print(f"  reasoning: {r[:160]}{'...' if len(r) > 160 else ''}")
    print(f"  content: {msg.get('content')!r}"[:400])
    if msg.get("tool_calls"):
        print(f"  tool_calls: {msg['tool_calls']}")


def main():
    print(json.loads(urllib.request.urlopen(BASE + "/models").read()))
    fails = 0

    # 1. plain, then a second turn on the same conversation
    msgs = [{"role": "user", "content": "What is the capital of Vietnam? One sentence."}]
    t = time.time()
    st, r = post({"model": "x", "messages": msgs, "reasoning_effort": "low", "max_tokens": 400})
    m = r["choices"][0]["message"]
    show("plain", m, r["usage"], time.time() - t)
    fails += st != 200 or "Hanoi" not in (m["content"] or "") + (m.get("reasoning_content") or "")
    # OpenAI fields: refusal, system_fingerprint, reasoning_tokens (with </think>, < completion_tokens)
    rt = r["usage"].get("completion_tokens_details", {}).get("reasoning_tokens")
    print(f"  refusal {m.get('refusal', 'MISSING')!r}, fingerprint {r.get('system_fingerprint')}, reasoning_tokens {rt}")
    fails += "refusal" not in m or not str(r.get("system_fingerprint", "")).startswith("fp_")
    fails += not rt or not 0 < rt < r["usage"]["completion_tokens"]
    msgs += [{"role": "assistant", "content": m["content"], "reasoning_content": m.get("reasoning_content")},
             {"role": "user", "content": "And of France?"}]
    t = time.time()
    st, ev = post({"messages": msgs, "reasoning_effort": "low", "max_tokens": 400, "stream": True, "cache_prompt": True,
                   "stream_options": {"include_usage": True}}, stream=True)
    rs, c, calls, fin, usage = collect(ev)
    show(f"stream, 2nd turn ({len(ev)} events, finish {fin})", {"content": c, "reasoning_content": rs}, usage, time.time() - t)
    fails += st != 200 or "Paris" not in c or not usage or usage["prompt_tokens_details"]["cached_tokens"] == 0

    # 2. tools: the call, then the result
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "What's the weather in Hanoi right now, in celsius?"}]
    t = time.time()
    st, r = post({"messages": msgs, "tools": tools, "reasoning_effort": "low", "max_tokens": 600})
    m = r["choices"][0]["message"]
    show(f"tool call (finish {r['choices'][0]['finish_reason']})", m, r["usage"], time.time() - t)
    tc = (m.get("tool_calls") or [None])[0]
    if not tc or tc["function"]["name"] != "get_weather" or "city" not in json.loads(tc["function"]["arguments"]):
        fails += 1
    else:
        msgs += [m, {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"temp_c": 31, "sky": "thunderstorms"})}]
        t = time.time()
        st, ev = post({"messages": msgs, "tools": tools, "reasoning_effort": "low", "max_tokens": 600, "stream": True,
                       "stream_options": {"include_usage": True}}, stream=True)
        rs, c, calls, fin, usage = collect(ev)
        show(f"after the tool result (finish {fin})", {"content": c, "reasoning_content": rs}, usage, time.time() - t)
        fails += st != 200 or "31" not in c

    # 2b. parallel_tool_calls: two cities; false gives at most one call
    msgs = [{"role": "user", "content": "What's the weather in Hanoi and in Paris right now? Check both."}]
    for par in (True, False):
        st, r = post({"messages": msgs, "tools": tools, "reasoning_effort": "low", "max_tokens": 600,
                      "parallel_tool_calls": par})
        n = len(r["choices"][0]["message"].get("tool_calls") or [])
        print(f"--- parallel_tool_calls {par}: {n} call(s), finish {r['choices'][0]['finish_reason']}")
        fails += st != 200 or n == 0 or (not par and n != 1)

    # 3. an image as a data: URL
    b64 = base64.b64encode(open(IMAGE, "rb").read()).decode()
    t = time.time()
    st, r = post({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        {"type": "text", "text": "Describe this picture in one sentence."}]}],
        "reasoning_effort": "off", "max_tokens": 120})
    show("image", r["choices"][0]["message"], r.get("usage"), time.time() - t)
    fails += st != 200

    # 4. errors
    for body in ({"messages": []}, {"messages": [{"role": "robot", "content": "x"}]},
                 {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]},
                 {"messages": [{"role": "user", "content": "x"}], "n": 2},
                 {"messages": [{"role": "user", "content": "x"}], "tool_choice": "required", "tools": tools}):
        st, r = post(body)
        print(f"--- error {st}: {r.get('error', {}).get('message')}")
        fails += st != 400

    # CORS off by default: a preflight is refused, no Allow-Origin header
    req = urllib.request.Request(BASE + "/chat/completions", method="OPTIONS")
    try:
        code = urllib.request.urlopen(req, timeout=30).status
    except urllib.error.HTTPError as e:
        code = e.code
    print(f"--- OPTIONS (CORS off): {code}")
    fails += code != 405

    # 5. two at once: both answered, one after the other
    res = {}

    def one(k):
        res[k] = post({"messages": [{"role": "user", "content": f"Say only the number {k}."}], "reasoning_effort": "off",
                       "max_tokens": 20})

    t = time.time()
    th = [threading.Thread(target=one, args=(k,)) for k in (11, 22)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    for k, (st, r) in res.items():
        print(f"--- queued {k}: {st} {r['choices'][0]['message']['content']!r}")
        fails += st != 200 or str(k) not in (r["choices"][0]["message"]["content"] or "")
    print(f"    both in {time.time() - t:.1f} s")
    print("all passed" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
