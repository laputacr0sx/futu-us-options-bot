"""Allow running package via `python -m futu_bot`."""

import sys

from futu_bot.cli import main

if __name__ == "__main__":
    sys.exit(main())
