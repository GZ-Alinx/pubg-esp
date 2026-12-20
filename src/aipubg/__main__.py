"""Entry point for PyInstaller onefile build.

When frozen (exe), launches the GUI directly with crash-safe error handling.
When running as module, delegates to pipeline.main().
"""

import sys
import traceback


def _is_frozen() -> bool:
    return getattr(sys, "frozen", False)


if _is_frozen():
    # --- Setup logging FIRST (before any other aipubg imports) ---
    try:
        from aipubg.logger import setup_logging, get_logger
        setup_logging()
    except Exception:
        pass  # logger itself might fail; we'll catch below

    log = None
    try:
        log = get_logger("main") if 'get_logger' in dir() else None
    except Exception:
        pass

    def _log(level, msg):
        """Fallback logging that works even if logger is broken."""
        if log:
            getattr(log, level)(msg)
        # Also write to a startup.log next to exe as ultimate fallback
        try:
            import os
            exe_dir = os.path.dirname(sys.executable)
            with open(os.path.join(exe_dir, "startup_error.log"), "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:
            pass

    _log("info", "=" * 60)
    _log("info", "AIPUBG exe starting (frozen mode)")
    _log("info", "Python: %s" % sys.version)
    _log("info", "CWD: %s" % __import__('os').getcwd())

    # --- Launch GUI with crash protection ---
    try:
        from aipubg.gui import ControlPanel
        _log("info", "[main] importing gui OK")
        cp = ControlPanel()
        _log("info", "[main] ControlPanel created, entering mainloop")
        cp.run()
    except Exception as e:
        err_msg = traceback.format_exc()
        _log("error", "[main] FATAL startup crash:\n%s" % err_msg)

        # Try to show error in a messagebox so user can see it
        try:
            import tkinter.messagebox as mb
            root = __import__('tkinter').Tk()
            root.withdraw()
            mb.showerror(
                "AIPUBG - Startup Error",
                f"Startup failed:\n\n{e}\n\nSee startup_error.log for details."
            )
            root.destroy()
        except Exception:
            pass

        # Keep console window open (for --console builds)
        try:
            input("\nPress Enter to exit...")
        except (EOFError, KeyboardInterrupt):
            pass
else:
    # Normal module execution
    from aipubg.pipeline import main
    main()