"""Local dashboard server. Bind to loopback and inspect the selected sample on demand."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from dataset import Dataset
from inspect_parts import csv_text, run
from render import evidence_crop, jpeg, panels

WEB = Path(__file__).with_name('web')


def dashboard_handler(dataset):
    samples = {sample.key: sample for sample in dataset.samples}
    cache = OrderedDict()
    lock = Lock()

    def result(key, assisted, refresh=False):
        if key not in samples:
            raise KeyError(key)
        token = (key, assisted)
        with lock:
            if refresh or token not in cache:
                cache[token] = run(dataset, samples[key], assisted)
            cache.move_to_end(token)
            while len(cache) > 2:
                cache.popitem(last=False)
            return cache[token]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, content_type, status=200, attachment=None):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200, attachment=None):
            self.reply(json.dumps(value, ensure_ascii=False).encode(), 'application/json; charset=utf-8',
                       status, attachment)

        def do_GET(self):
            request = urlparse(self.path)
            query = {key: value[0] for key, value in parse_qs(request.query).items()}
            route = request.path
            try:
                if route == '/api/samples':
                    self.send_json([{'key': s.key, 'case': s.case, 'name': Path(s.real).name,
                                     'reference': bool(s.reference and s.real != s.reference)} for s in samples.values()])
                elif route in ('/', '/app.css', '/app.js'):
                    name, mime = {'/': ('index.html', 'text/html'), '/app.css': ('app.css', 'text/css'),
                                  '/app.js': ('app.js', 'text/javascript')}[route]
                    self.reply((WEB/name).read_bytes(), mime+'; charset=utf-8')
                elif route in ('/api/report', '/api/export', '/api/panel', '/api/crop'):
                    key = query.get('sample', '')
                    assisted = query.get('reference') == '1'
                    report, cad, real, visuals = result(key, assisted, route == '/api/report' and query.get('run') == '1')
                    if route == '/api/report':
                        self.send_json(report)
                    elif route == '/api/export':
                        if query.get('format') == 'csv':
                            self.reply(csv_text(report).encode(), 'text/csv; charset=utf-8', attachment=key+'.csv')
                        else:
                            self.send_json(report, attachment=key+'.json')
                    elif route == '/api/panel':
                        images = panels(report, cad, real, visuals, query.get('overlay') != '0')
                        self.reply(jpeg(images[query.get('view') == 'real']), 'image/jpeg')
                    else:
                        part = next(p for p in report['parts'] if str(p['id']) == query.get('id'))
                        if query.get('view') == 'real':
                            crop = evidence_crop(real, part['expected_bbox']) if report['registration']['reliable'] else None
                        else:
                            crop = evidence_crop(cad, part['cad_bbox'])
                        if crop is None:
                            self.send_error(404)
                        else:
                            self.reply(jpeg(crop, 90), 'image/jpeg')
                else:
                    self.send_error(404)
            except (KeyError, StopIteration):
                self.send_json({'error': 'Sample or component not found'}, 404)
            except BrokenPipeError:
                pass
            except (ValueError, OSError) as exc:
                self.send_json({'error': str(exc)}, 422)

    return Handler


def build_server(dataset, port):
    return ThreadingHTTPServer(('127.0.0.1', port), dashboard_handler(dataset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='?', default='AI_sample_CAD')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    with build_server(Dataset(args.dataset), args.port) as server:
        print(f'CADInspect  http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
