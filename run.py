"""
ACWM Run Script
Entry point for starting the application.
"""
import argparse
import os
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(
        description="ACWM - Adaptive Context-Window Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py frontend        Start the Streamlit dashboard
  python run.py backend         Start the FastAPI backend
  python run.py both            Start both backend and frontend
  python run.py test            Run all tests
        """,
    )
    parser.add_argument(
        "command",
        choices=["frontend", "backend", "both", "test"],
        help="Component to start",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Backend host")
    parser.add_argument("--backend-port", type=int, default=8000, help="Backend port")
    parser.add_argument("--frontend-port", type=int, default=8501, help="Frontend port")

    args = parser.parse_args()

    # Ensure we're in the project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    # Add project root to Python path
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    if args.command == "backend":
        start_backend(args.host, args.backend_port)
    elif args.command == "frontend":
        start_frontend(args.frontend_port)
    elif args.command == "both":
        start_both(args.host, args.backend_port, args.frontend_port)
    elif args.command == "test":
        run_tests()


def start_backend(host: str, port: int):
    """Start the FastAPI backend server."""
    print(f"Starting ACWM Backend on {host}:{port}...")
    try:
        import uvicorn
        uvicorn.run(
            "app.backend.main:app",
            host=host,
            port=port,
            reload=True,
            log_level="info",
        )
    except ImportError:
        print("Error: uvicorn not installed. Run: pip install uvicorn")
        sys.exit(1)


def start_frontend(port: int):
    """Start the Streamlit frontend."""
    print(f"Starting ACWM Frontend on port {port}...")
    dashboard_path = os.path.join("app", "frontend", "dashboard.py")
    if not os.path.exists(dashboard_path):
        print(f"Error: Dashboard not found at {dashboard_path}")
        sys.exit(1)
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", dashboard_path, "--server.port", str(port)],
        check=True,
    )


def start_both(host: str, backend_port: int, frontend_port: int):
    """Start both backend and frontend.

    The backend is launched as a **child process** (``subprocess.Popen``) rather
    than a ``threading.Thread``: Uvicorn's ``--reload`` supervisor installs
    signal handlers, and a signal handler can only be registered from the main
    thread of the main interpreter. Running it in a thread therefore crashes
    with ``ValueError: signal only works in main thread of the main
    interpreter``. A child process keeps signal handling inside its own main
    thread and gives us a handle to shut it down cleanly.
    """
    print(f"Starting ACWM Backend on {host}:{backend_port}...")
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.backend.main:app",
            "--host",
            host,
            "--port",
            str(backend_port),
            "--reload",
            "--log-level",
            "info",
        ]
    )

    try:
        time.sleep(2)  # Give backend time to start
        # Start frontend in main thread; Ctrl+C / normal exit lands in finally.
        start_frontend(frontend_port)
    finally:
        _stop_backend(backend_proc)


def _stop_backend(backend_proc):
    """Terminate the backend child process, escalating to kill if needed."""
    if backend_proc is None:
        return
    try:
        backend_proc.terminate()
        backend_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        backend_proc.kill()
        backend_proc.wait()


def run_tests():
    """Run the test suite."""
    print("Running ACWM Test Suite...")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
