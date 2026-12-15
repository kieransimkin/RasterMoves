"""Entry point for the lightweight standalone tray build."""
from multiprocessing import freeze_support

from rastermoves.moves_tray import main

if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
