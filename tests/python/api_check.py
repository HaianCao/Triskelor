"""Checks /v1/responses (OpenAI Responses) and /v1/messages (Anthropic Messages) of triskelor --serve.

  python tests/python/api_check.py [http://127.0.0.1:8000/v1] [image.jpg]

Plain urllib (no SDK): the shapes are checked field by field, streams are rebuilt from their events
and compared with what the events' final object says.
"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # replies are in any script

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1"
IMAGE = sys.argv[2] if len(sys.argv) > 2 else r"C:\Windows\Web\Screen\img103.jpg"
fails = 0


def check(ok, what):
    global fails
    if not ok:
        fails += 1
        print(f"  FAIL: {what}")


def post(path, body, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), h)
    try:
        r = urllib.request.urlopen(req, timeout=900)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), None
    if not body.get("stream"):
        return r.status, json.loads(r.read()), None
    events, name = [], None
    for line in r:
        line = line.decode().rstrip("\r\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            check(name == data.get("type"), f"event name {name} != type {data.get('type')}")
            events.append(data)
    return r.status, None, events


# ---------------------------------------------------------------- Responses

def out_text(resp):
    return "".join(p["text"] for it in resp["output"] if it["type"] == "message" for p in it["content"])


def calls_of(resp):
    return [it for it in resp["output"] if it["type"] == "function_call"]


TOOLS_R = [{"type": "function", "name": "get_weather", "description": "Current weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def responses():
    print("=== /v1/responses")
    t = time.time()
    st, r, _ = post("/responses", {"model": "x", "instructions": "Answer in one short sentence.",
                                    "input": "What is the capital of Vietnam?", "reasoning": {"effort": "low"},
                                    "max_output_tokens": 400})
    print(f"--- plain {st} ({time.time() - t:.1f} s): {out_text(r)!r}  usage {r['usage']}")
    check(st == 200 and r["object"] == "response" and r["status"] == "completed", "plain: status")
    check("Hanoi" in out_text(r), "plain: Hanoi")
    check([it["type"] for it in r["output"]][:1] == ["reasoning"], "plain: reasoning item first")
    check(r["usage"]["output_tokens_details"]["reasoning_tokens"] > 0, "plain: reasoning_tokens")
    check(r["instructions"] == "Answer in one short sentence.", "plain: instructions echoed")

    st, r2, _ = post("/responses", {"previous_response_id": r["id"], "input": "And of France?", "cache_prompt": True,
                                     "instructions": "Answer in one short sentence.", "reasoning": {"effort": "low"},
                                     "max_output_tokens": 400})
    print(f"--- previous_response_id {st}: {out_text(r2)!r}  cached {r2['usage']['input_tokens_details']['cached_tokens']}")
    check(st == 200 and "Paris" in out_text(r2), "follow-up: Paris")
    check(r2["usage"]["input_tokens_details"]["cached_tokens"] > 0, "follow-up: state reused")
    check(r2["previous_response_id"] == r["id"], "follow-up: previous_response_id echoed")

    # tools, streamed: the call, then its output on previous_response_id
    st, _, ev = post("/responses", {"input": "What's the weather in Hanoi right now?", "tools": TOOLS_R,
                                     "reasoning": {"effort": "low"}, "max_output_tokens": 600, "stream": True})
    types = [e["type"] for e in ev]
    final = ev[-1]["response"]
    print(f"--- tool call, stream {st}: {len(ev)} events, last {types[-1]}, calls "
          f"{[(c['name'], c['arguments']) for c in calls_of(final)]}")
    check(types[:2] == ["response.created", "response.in_progress"] and types[-1] == "response.completed", "stream: frame")
    check([e["sequence_number"] for e in ev] == list(range(len(ev))), "stream: sequence numbers")
    added = [e for e in ev if e["type"] == "response.output_item.added"]
    done = [e for e in ev if e["type"] == "response.output_item.done"]
    check(len(added) == len(done) == len(final["output"]), "stream: items added / done / output")
    check([d["item"] for d in done] == final["output"], "stream: done items == final output")
    for d in done:  # deltas rebuild each item
        it = d["item"]
        if it["type"] == "function_call":
            dl = "".join(e["delta"] for e in ev if e["type"] == "response.function_call_arguments.delta" and e["item_id"] == it["id"])
            check(dl == it["arguments"], "stream: argument deltas")
        else:
            kind = "response.reasoning_text.delta" if it["type"] == "reasoning" else "response.output_text.delta"
            dl = "".join(e["delta"] for e in ev if e["type"] == kind and e["item_id"] == it["id"])
            check(dl == it["content"][0]["text"], f"stream: {it['type']} deltas")
    calls = calls_of(final)
    check(len(calls) == 1 and calls[0]["name"] == "get_weather" and "Hanoi" in calls[0]["arguments"], "stream: the call")
    if calls:
        st, r3, _ = post("/responses", {"previous_response_id": final["id"], "tools": TOOLS_R, "reasoning": {"effort": "low"},
                                         "max_output_tokens": 600, "input": [{"type": "function_call_output",
                                         "call_id": calls[0]["call_id"], "output": json.dumps({"temp_c": 31, "sky": "rain"})}]})
        print(f"--- after function_call_output {st}: {out_text(r3)!r}")
        check(st == 200 and "31" in out_text(r3), "tool result: 31")

    # the whole conversation as items, no stored state (store false)
    items = [{"role": "user", "content": [{"type": "input_text", "text": "What's the weather in Paris?"}]},
             {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Need the tool."}]},
             {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
             {"type": "function_call_output", "call_id": "call_1", "output": "{\"temp_c\": 12, \"sky\": \"cloudy\"}"}]
    st, r4, _ = post("/responses", {"input": items, "tools": TOOLS_R, "store": False, "reasoning": {"effort": "low"},
                                     "max_output_tokens": 600})
    print(f"--- items input {st}: {out_text(r4)!r}")
    check(st == 200 and "12" in out_text(r4), "items: 12")
    st, r5, _ = post("/responses", {"previous_response_id": r4["id"], "input": "x"})
    check(st == 404 and "error" in r5, "store false: not kept")

    st, r6, _ = post("/responses", {"input": "Count from 1 to 50.", "reasoning": {"effort": "none"}, "max_output_tokens": 8})
    print(f"--- max_output_tokens {st}: status {r6['status']}, {r6['incomplete_details']}")
    check(r6["status"] == "incomplete" and r6["incomplete_details"]["reason"] == "max_output_tokens", "incomplete")

    b64 = base64.b64encode(open(IMAGE, "rb").read()).decode()
    st, r7, _ = post("/responses", {"reasoning": {"effort": "none"}, "max_output_tokens": 100, "input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/jpeg;base64," + b64},
        {"type": "input_text", "text": "Describe this picture in one sentence."}]}]})
    print(f"--- image {st}: {out_text(r7)!r}")
    check(st == 200 and out_text(r7), "image")

    for body in ({"input": "x", "tools": [{"type": "web_search"}]}, {"input": "x", "text": {"format": {"type": "json_object"}}},
                 {"input": [{"type": "item_reference", "id": "x"}]}):
        st, e, _ = post("/responses", body)
        print(f"--- error {st}: {e['error']['message']}")
        check(st == 400 and e["error"]["type"] == "invalid_request_error", "error shape")


# ---------------------------------------------------------------- Messages

AH = {"anthropic-version": "2023-06-01", "x-api-key": "unused"}
TOOLS_M = [{"name": "get_weather", "description": "Current weather of a city",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def text_of(msg):
    return "".join(b["text"] for b in msg["content"] if b["type"] == "text")


def rebuild(ev):
    """Anthropic stream events -> the message they describe."""
    check(ev[0]["type"] == "message_start" and ev[-1]["type"] == "message_stop", "stream: frame")
    msg = ev[0]["message"]
    blocks = {}
    for e in ev[1:-1]:
        t = e["type"]
        if t == "content_block_start":
            check(e["index"] == len(blocks), "stream: block index")
            blocks[e["index"]] = dict(e["content_block"], _json="")
        elif t == "content_block_delta":
            b, d = blocks[e["index"]], e["delta"]
            if d["type"] == "text_delta": b["text"] += d["text"]
            elif d["type"] == "thinking_delta": b["thinking"] += d["thinking"]
            elif d["type"] == "input_json_delta": b["_json"] += d["partial_json"]
            elif d["type"] == "signature_delta": b["signature"] += d["signature"]
        elif t == "message_delta":
            msg.update(e["delta"])
            msg["usage"].update(e["usage"])
    out = []
    for i in sorted(blocks):
        b = blocks[i]
        j = b.pop("_json")
        if b["type"] == "tool_use":
            b["input"] = json.loads(j)
        out.append(b)
    msg["content"] = out
    return msg


def messages():
    print("=== /v1/messages")
    st, m, _ = post("/messages", {"model": "x", "max_tokens": 300, "system": "Answer in one short sentence.",
                                   "thinking": {"type": "disabled"},
                                   "messages": [{"role": "user", "content": "What is the capital of Vietnam?"}]}, AH)
    print(f"--- plain {st}: {text_of(m)!r}  stop {m['stop_reason']}  usage {m['usage']}")
    check(st == 200 and m["type"] == "message" and m["role"] == "assistant" and m["id"].startswith("msg_"), "plain: shape")
    check("Hanoi" in text_of(m) and m["stop_reason"] == "end_turn", "plain: Hanoi, end_turn")
    check([b["type"] for b in m["content"]] == ["text"], "plain: no thinking block")

    msgs = [{"role": "user", "content": "What is the capital of Vietnam?"}, {"role": "assistant", "content": m["content"]},
            {"role": "user", "content": [{"type": "text", "text": "And of France?"}]}]
    st, m2, _ = post("/messages", {"max_tokens": 300, "system": [{"type": "text", "text": "Answer in one short sentence."}],
                                    "thinking": {"type": "disabled"}, "messages": msgs, "cache_prompt": True}, AH)
    print(f"--- 2nd turn {st}: {text_of(m2)!r}  usage {m2['usage']}")
    check("Paris" in text_of(m2) and m2["usage"]["cache_read_input_tokens"] > 0, "2nd turn: Paris, cache read")

    # thinking + tools, streamed; then the tool_result
    q = [{"role": "user", "content": "What's the weather in Hanoi right now?"}]
    st, _, ev = post("/messages", {"max_tokens": 800, "thinking": {"type": "enabled", "budget_tokens": 1024},
                                    "tools": TOOLS_M, "messages": q, "stream": True}, AH)
    m3 = rebuild(ev)
    kinds = [b["type"] for b in m3["content"]]
    print(f"--- tool call, stream {st}: {len(ev)} events, blocks {kinds}, stop {m3['stop_reason']}, "
          f"usage {m3['usage']}")
    check(kinds[0] == "thinking" and kinds[-1] == "tool_use" and m3["stop_reason"] == "tool_use", "stream: blocks")
    tu = [b for b in m3["content"] if b["type"] == "tool_use"]
    check(tu and tu[0]["name"] == "get_weather" and tu[0]["input"].get("city") == "Hanoi" and tu[0]["id"].startswith("toolu_"),
          "stream: tool_use")
    if tu:
        q += [{"role": "assistant", "content": m3["content"]},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"],
                                            "content": [{"type": "text", "text": "{\"temp_c\": 31, \"sky\": \"rain\"}"}]}]}]
        st, m4, _ = post("/messages", {"max_tokens": 800, "thinking": {"type": "enabled", "budget_tokens": 1024},
                                        "tools": TOOLS_M, "messages": q}, AH)
        print(f"--- after tool_result {st}: {text_of(m4)!r}  cache read {m4['usage']['cache_read_input_tokens']}")
        check(st == 200 and "31" in text_of(m4), "tool result: 31")

    st, m5, _ = post("/messages", {"max_tokens": 200, "thinking": {"type": "disabled"}, "stop_sequences": ["5"],
                                    "messages": [{"role": "user", "content": "Count from 1 to 10, comma separated."}]}, AH)
    print(f"--- stop_sequences {st}: {text_of(m5)!r} stop {m5['stop_reason']} {m5['stop_sequence']!r}")
    check(m5["stop_reason"] == "stop_sequence" and m5["stop_sequence"] == "5", "stop_sequence")
    st, m6, _ = post("/messages", {"max_tokens": 5, "thinking": {"type": "disabled"},
                                    "messages": [{"role": "user", "content": "Count from 1 to 50."}]}, AH)
    check(m6["stop_reason"] == "max_tokens" and m6["usage"]["output_tokens"] == 5, "max_tokens")

    b64 = base64.b64encode(open(IMAGE, "rb").read()).decode()
    img = {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                                       {"type": "text", "text": "Describe this picture in one sentence."}]}
    st, ct, _ = post("/messages/count_tokens", {"messages": [img]}, AH)
    print(f"--- count_tokens {st}: {ct}")
    check(st == 200 and ct["input_tokens"] > 1000, "count_tokens")
    st, m7, _ = post("/messages", {"max_tokens": 100, "thinking": {"type": "disabled"}, "messages": [img]}, AH)
    print(f"--- image {st}: {text_of(m7)!r}  input {m7['usage']}")
    check(st == 200 and text_of(m7), "image")

    for body in ({"max_tokens": 10, "messages": []},
                 {"max_tokens": 10, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]},
                 {"max_tokens": 10, "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                  "messages": [{"role": "user", "content": "x"}]}):
        st, e, _ = post("/messages", body, AH)
        print(f"--- error {st}: {e}")
        check(st == 400 and e["type"] == "error" and e["error"]["type"] == "invalid_request_error", "error shape")
    req = urllib.request.Request(BASE + "/models", headers=AH)
    lm = json.loads(urllib.request.urlopen(req).read())
    print(f"--- models (anthropic): {lm}")
    check(lm["data"][0]["type"] == "model" and "has_more" in lm, "anthropic model list")


def main():
    responses()
    messages()
    print("all passed" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
