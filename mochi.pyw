"""Start Mochi. Runs without a console window via pythonw."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mochi.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
