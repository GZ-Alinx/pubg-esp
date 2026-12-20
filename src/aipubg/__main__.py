"""Entry point for PyInstaller onefile build.

When frozen (exe), launches the GUI directly.
When running as module, delegates to pipeline.main().
"""

import sys


def _is_frozen() -> bool:
    return getattr(sys, "frozen", False)


if _is_frozen():
    # PyInstaller exe: launch GUI control panel
    from aipubg.logger import setup_logging
    setup_logging()
    from aipubg.gui import ControlPanel
    cp = ControlPanel()
    cp.run()
else:
    # Normal module execution
    from aipubg.pipeline import main
    main()