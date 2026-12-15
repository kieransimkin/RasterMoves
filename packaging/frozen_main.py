from multiprocessing import freeze_support
import sys

if __name__ == "__main__":
    freeze_support()
    if sys.argv[1:2] == ["--bitmap-tray"]:
        from rastermoves.moves_tray import main
        raise SystemExit(main(sys.argv[2:]))
    from rastermoves.desktop import main
    raise SystemExit(main())
