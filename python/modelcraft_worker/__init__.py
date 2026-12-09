"""ModelCraft training worker.

This package is embedded into the ModelCraft desktop app and extracted into the
app data folder. The Rust UI starts it as ``python -m modelcraft_worker <cmd>``
and talks to it with JSON lines (see ``events.py``).
"""

__version__ = "0.1.0"
