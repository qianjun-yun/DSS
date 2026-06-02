"""
One-click local server for the DSS dashboards (enables req 1+2: live data reload).

Run this, then open the dashboards via the printed http://localhost URL.
After re-running any run_*.py (which overwrites the *_timeline.json files),
just refresh the browser (F5) and the dashboard fetches the new data.

No external dependencies — uses Python's built-in http.server.
Works on Windows / macOS / Linux. Stop with Ctrl+C.
"""
import http.server, socketserver, webbrowser, os, sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=DIRECTORY, **k)
    def end_headers(self):
        # disable caching so refresh always gets fresh JSON
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    os.chdir(DIRECTORY)
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        url = f"http://localhost:{PORT}/dss_portal.html"
        print(f"DSS dashboards served at http://localhost:{PORT}/")
        print(f"Opening portal: {url}")
        print("Re-run any run_*.py then refresh the browser to see new data.")
        print("Press Ctrl+C to stop.")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped.")
