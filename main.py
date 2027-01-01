"""Start the skymap server: ``uv run main.py [--port N] [--no-browser]``.

Equivalent to the ``skymap`` console script, but puts ``src/`` on the import
path itself instead of relying on the editable install's ``.pth`` file. That
matters when the project lives in an iCloud-synced folder: the sync service
marks files inside ``.venv`` hidden, and Python 3.13+ skips hidden ``.pth``
files, so ``import skymap`` would otherwise fail.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from skymap.server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
