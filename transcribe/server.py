"""Run the API server with JSON logs: python -m transcribe.server [--host 127.0.0.1] [--port 8000]"""

import argparse

import uvicorn

from transcribe.api.app import create_app
from transcribe.log import setup_logging


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m transcribe.server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    setup_logging(args.log_level)
    # log_config=None keeps uvicorn's loggers on our JSON handler instead of its own format.
    uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
