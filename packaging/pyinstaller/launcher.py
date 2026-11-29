"""Entry script of the frozen CardioPyTomo (PyInstaller): the same ``main()`` as the ``cardiopytomo`` command."""

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()  # before anything else, in case a library re-launches the executable
    from cardiopytomo.main import main

    raise SystemExit(main())
