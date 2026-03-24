#!/usr/bin/env python3
"""llama.cpp Dashboard — Real-time browser monitoring for llama.cpp inference servers.

Usage:
    python main.py --llama-url http://localhost:8080
    python main.py --llama-url http://localhost:8080 --port 8081 --poll-interval 3
"""

import argparse

import uvicorn

import server
from collector import LlamaCollector


def main():
    parser = argparse.ArgumentParser(
        description="llama.cpp Dashboard — real-time browser monitoring for llama.cpp inference servers",
    )
    parser.add_argument(
        "--llama-url",
        required=True,
        help="Base URL of the llama.cpp server (e.g. http://localhost:8080)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Dashboard port (default: 8000)")
    parser.add_argument(
        "--gpu-metrics-url",
        default=None,
        help="URL of the GPU metrics server (e.g. http://localhost:9090)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="Seconds between metric polls (default: 1.0)",
    )
    args = parser.parse_args()

    server.collector = LlamaCollector(
        base_url=args.llama_url,
        gpu_metrics_url=args.gpu_metrics_url,
        poll_interval=args.poll_interval,
    )

    print(f"\n  llama.cpp Dashboard")
    print(f"  Monitoring : {args.llama_url}")
    if args.gpu_metrics_url:
        print(f"  GPU metrics: {args.gpu_metrics_url}")
    print(f"  Dashboard  : http://{args.host}:{args.port}")
    print(f"  Poll every : {args.poll_interval}s\n")

    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
