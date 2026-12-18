from multiprocessing import freeze_support
from pathlib import Path
import sys

if __name__ == "__main__":
    freeze_support()
    if sys.argv[1:2] in (["--vibeflow"], ["--bitmap-tray"]):
        from danceflow_vibeflow.moves_tray import main
        raise SystemExit(main(sys.argv[2:]))
    if Path(sys.executable).stem.lower() == "rastermovescli" or sys.argv[1:2] == ["--cli"]:
        from rastermoves.cli import main
        arguments = sys.argv[2:] if sys.argv[1:2] == ["--cli"] else sys.argv[1:]
        raise SystemExit(main(arguments))
    from rastermoves.desktop import main
    raise SystemExit(main())
