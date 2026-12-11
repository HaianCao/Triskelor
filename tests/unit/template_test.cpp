// template_test - the chat template (src/host/chat_template.h) on test cases, for
// tests/python/template_check.py: reads a JSON list of cases
//   {"messages": [...], "tools": [...], "effort": "high", "preserve_thinking": true}
// and prints one line per case: "ids 1,2,3" or "error <message>". A case {"calls": [text...],
// "tools": [...]} parses tool call bodies instead: one line each, "call <JSON of name \x1f args>" or "nocall".
#include <cstdio>
#include <fstream>
#include <sstream>

#include "host/api_json.h"
#include "host/chat_template.h"
#include "host/tokenizer.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: template_test <tokenizer.json> <cases.json>\n");
    return 2;
  }
  xe::Tokenizer tok(argv[1]);
  xe::ChatTemplate tmpl(tok);
  std::ifstream f(argv[2], std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const xe::Json cases = xe::Json::parse(ss.str());
  for (const xe::Json& c : cases.a) {
    try {
      if (const xe::Json* calls = c.get("calls")) {
        const auto tools = xe::ChatTemplate::normalize_tools(c.get("tools"));
        for (const xe::Json& b : calls->a) {
          std::string name, args;
          if (xe::parse_tool_call(b.s, tools, name, args)) std::printf("call %s\n", xe::Json::str(name + "\x1f" + args).dump().c_str());
          else std::printf("nocall\n");
        }
        continue;
      }
      xe::ChatTemplate::Options o;
      if (const xe::Json* e = c.get("effort")) o.effort = e->s;
      if (const xe::Json* p = c.get("preserve_thinking")) o.preserve_thinking = p->b;
      const auto ids = tmpl.render(*c.get("messages"), c.get("tools"), o);
      std::printf("ids ");
      for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? ",%d" : "%d", ids[i]);
      std::printf("\n");
    } catch (const std::exception& e) {
      std::printf("error %s\n", e.what());
    }
  }
  return 0;
}
