"""Unit tests for lossless prompt canonicalization (#41, ContextPilot)."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import server

req_a = {
    "model": "deepseek-v4.1-flash",
    "tools": [
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "number"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}, "type": "object"}}},
    ],
    "messages": [{"role": "system", "content": "sys"}, {"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
}
req_b = {
    "model": "deepseek-v4.1-flash",
    "tools": [
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "read", "parameters": {"properties": {"a": {"type": "number"}, "b": {"type": "string"}}, "type": "object"}}},
    ],
    "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
}
server._canonicalize_chat_request(req_a)
server._canonicalize_chat_request(req_b)
assert json.dumps(req_a) == json.dumps(req_b), (req_a, req_b)
assert [t["function"]["name"] for t in req_a["tools"]] == ["bash", "read"]
assert len(req_a["messages"]) == 2
print("prompt canonicalize: ok")
