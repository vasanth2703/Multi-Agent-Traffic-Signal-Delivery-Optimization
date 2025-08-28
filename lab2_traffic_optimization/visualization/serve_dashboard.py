import http.server
import socketserver
import webbrowser
import os
import sys
import threading
import time
import argparse

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        # Suppress log messages
        pass

def start_server(port=8000):
    with socketserver.TCPServer(("localhost", port), Handler) as httpd:
        print(f"Server started at http://localhost:{port}")
        print("Press Ctrl+C to stop the server")
        httpd.serve_forever()

def open_browser(port=8000):
    # Wait a moment for the server to start
    time.sleep(1)
    webbrowser.open(f"http://localhost:{port}/dashboard.html")

def parse_args():
    parser = argparse.ArgumentParser(description="Serve Traffic Optimization Dashboard")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to run the dashboard server on")
    return parser.parse_args()


def main(port=None):
    if port is None:
        args = parse_args()
        port = args.port
    
    print("Starting Traffic Optimization Dashboard...")
    print(f"Serving from directory: {DIRECTORY}")
    print(f"Dashboard will be available at http://localhost:{port}/dashboard.html")
    
    # Start the server in a separate thread
    server_thread = threading.Thread(target=start_server, args=(port,))
    server_thread.daemon = True
    server_thread.start()
    
    # Open the browser
    open_browser(port)
    
    try:
        # Keep the main thread alive
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)

if __name__ == "__main__":
    main()