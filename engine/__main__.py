"""python -m engine --port N [--parent-pid P] [--token T]: the local enhancement engine (engine/server.py)."""
import sys

from engine.server import main

sys.exit(main())
