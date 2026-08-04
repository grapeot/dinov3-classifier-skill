"""Allow ``python -m dinov3_classifier`` to run the CLI."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
