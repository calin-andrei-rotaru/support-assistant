"""A local stand-in for the Claude API that plays back scripted replies.

It lets tests run the real SDK and the real agent loop, but says nothing about model quality.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


def tool(name, **arguments):
    return {"stop_reason": "tool_use", "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": arguments}]}


def final(**changes):
    draft = {"decision": "answer", "category": "network", "about": "VPN",
             "affected": "one_person", "can_work": "no", "ticket_language": "English", "reply": "Please flush DNS.",
             "internal_note": "Likely stale DNS.", "citations": [{"document_id": "KB-101", "quote": "Reconnecting after a DNS flush fixes most cases."}]}
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(draft | changes)}]}


class FakeApi:
    def __init__(self, script, port=0):
        self.script, self.requests = list(script), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                step = outer.script[min(len(outer.requests), len(outer.script)) - 1]
                status = step.get("status", 200)
                body = {"type": "error", "error": {"type": "api_error", "message": "down"}} if status != 200 else {
                    "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 5}, **step}
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
