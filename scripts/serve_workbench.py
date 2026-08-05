#!/usr/bin/env python3
"""Serve a generated DINOv3 visual workbench directory."""

import argparse

from dinov3_classifier.workbench import serve_workbench


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve_workbench(args.directory, args.host, args.port)


if __name__ == "__main__":
    main()
