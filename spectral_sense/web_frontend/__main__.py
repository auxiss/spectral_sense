"""Launch the Spectral Sense web server."""

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Run the Spectral Sense web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("spectral_sense.web_frontend.app:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
