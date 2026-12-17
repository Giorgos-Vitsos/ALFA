# a small server that answers like an LLM program (Ollama, LM Studio, llama.cpp), so no model and no internet are needed
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# the lines of an answer as the server sends them
def answer_lines(*pieces):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode()
             for p in pieces]
    return lines + [b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n', b"data: [DONE]\n\n"]


ANSWER = answer_lines("71,2 ", "€ [1]")


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)  # 0: any port that is free
        self.url = f"http://127.0.0.1:{self.server_address[1]}/v1"
        self.requests = []  # (path, headers, body) of every request
        self.status = 200
        self.lines = ANSWER
        self.wait_before_last = threading.Event()  # the last line is sent after this is set
        self.wait_before_last.set()


class Handler(BaseHTTPRequestHandler):
    server: FakeServer

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers, json.loads(body)))
        self.send_response(self.server.status)
        self.end_headers()
        for line in self.server.lines[:-1]:
            self.wfile.write(line)
        self.server.wait_before_last.wait(10)
        self.wfile.write(self.server.lines[-1])

    def log_message(self, *args):
        pass


@contextmanager
def running_server():
    server = FakeServer()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server
    finally:
        server.wait_before_last.set()
        server.shutdown()
        thread.join()
        server.server_close()
