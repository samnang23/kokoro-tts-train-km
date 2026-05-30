from http.server import HTTPServer, BaseHTTPRequestHandler
import os

LOG_FILE = "/teamspace/studios/this_studio/.gemini/antigravity-ide/brain/5e84da1e-7459-4404-bb68-fcf60f2752be/.system_generated/tasks/task-378.log"

class LogHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-type', 'text/html; charset=utf-8')
        self.end_headers()
        
        try:
            with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
                # Get last 200 lines to show a good amount of history
                lines = f.readlines()[-200:]
                log_content = "".join(lines)
        except Exception as e:
            log_content = f"Error reading log: {str(e)}"
            
        html = f"""
        <html>
        <head>
            <meta http-equiv="refresh" content="2">
            <title>Live Training Log</title>
            <style>
                body {{ background-color: #0d1117; color: #c9d1d9; font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace; padding: 20px; line-height: 1.5; }}
                pre {{ white-space: pre-wrap; word-wrap: break-word; font-size: 14px; }}
                .header {{ border-bottom: 1px solid #30363d; padding-bottom: 10px; margin-bottom: 20px; }}
                h2 {{ margin: 0; font-weight: 500; }}
                .status {{ color: #3fb950; font-size: 14px; margin-top: 5px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>Live Training Output</h2>
                <div class="status">🟢 Auto-refreshing every 2 seconds</div>
            </div>
            <pre id="log">{log_content}</pre>
            <script>
                // Auto scroll to bottom
                window.scrollTo(0, document.body.scrollHeight);
            </script>
        </body>
        </html>
        """
        self.wfile.write(html.encode('utf-8'))

if __name__ == '__main__':
    server = HTTPServer(('0.0.0.0', 6008), LogHandler)
    print("Serving live log on port 6008...")
    server.serve_forever()
