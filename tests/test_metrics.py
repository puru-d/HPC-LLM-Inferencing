"""Check percentile interpolation and SSE token accounting against a fake server."""
import importlib.util
import json
from pathlib import Path
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

spec = importlib.util.spec_from_file_location('study', Path(__file__).resolve().parents[1] / 'scripts/study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class Handler(BaseHTTPRequestHandler):
    bad_count = False

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        # One chunk contains two tokens: chunk count must not equal token count.
        events = [{'content': 'hello world', 'tokens': [11, 12], 'stop': False},
                  {'content': '!', 'tokens': [13], 'stop': False},
                  {'content': '', 'tokens': [], 'stop': True,
                   'timings': {'predicted_n': 4 if self.bad_count else 3}}]
        for event in events:
            self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
            self.wfile.flush()


class MetricsTest(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(study.percentile([10, 20, 30], .5), 20)
        self.assertEqual(study.percentile([10, 20, 30], .95), 29)
        self.assertIsNone(study.percentile([], .95))

    def setUp(self):
        Handler.bad_count = False
        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.original_port = study.PORT
        study.PORT = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        study.PORT = self.original_port

    def test_stream_counts_token_ids(self):
        r = study.stream_request({'prompt': 'test'})
        self.assertTrue(r['ok'], r)
        self.assertEqual(r['output_tokens'], 3)
        self.assertEqual(r['token_ids'], [11, 12, 13])
        self.assertEqual(r['content'], 'hello world!')
        self.assertGreaterEqual(r['latency_s'], r['ttft_s'])

    def test_inconsistent_token_count_fails(self):
        Handler.bad_count = True
        r = study.stream_request({'prompt': 'test'})
        self.assertFalse(r['ok'])
        self.assertIn('accounting mismatch', r['error'])


if __name__ == '__main__':
    unittest.main()
