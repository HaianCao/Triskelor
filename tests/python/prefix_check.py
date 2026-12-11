# cache_prefix: fixed long instructions, then data that changes. argv: port, sequence of names
# (A, B, C, D = B without cache_prefix). Prints a hash and the start of each reply.
import hashlib, json, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # replies are in any script

URL = "http://127.0.0.1:%s/v1/chat/completions" % sys.argv[1]
RULES = "\n".join("Rule %d: if the data mentions the number %d or the colour %s, say so explicitly and explain why it matters for item %d."
                  % (i, i * 7, ["red", "green", "blue", "amber", "violet"][i % 5], i) for i in range(1, 121))
SYSTEM = "You are a careful analyst. Follow every rule below when you read the data.\n" + RULES
DATA = {
    "A": "Apples from the northern farm weighed 412 kg this week; the crates were painted green.",
    "B": "Bridges on route 9 were inspected; two of them need new steel cables before winter.",
    "C": "Carbon readings at the lab rose to 87 ppm after the blue ventilation unit failed.",
}


def ask(name):
    d = DATA["B" if name == "D" else name]
    body = {"model": "x", "temperature": 0, "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "Summarize the DATA in one short sentence.\n\nDATA:\n" + d}]}
    if name != "D":
        body["cache_prefix"] = True
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=7200))
    c = r["choices"][0]["message"]["content"]
    print("%s sha %s  %5.1f s  prompt %d  %r" % (name, hashlib.sha1(c.encode()).hexdigest()[:10], time.time() - t,
                                                   r["usage"]["prompt_tokens"], c[:90]), flush=True)


for n in sys.argv[2:]:
    ask(n)
