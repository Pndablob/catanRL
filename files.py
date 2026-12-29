"""Saving files safely, also on Windows, which refuses to replace a file that is open elsewhere
(in the GUI, a virus scanner or a sync program, for example)."""
import os
import shutil
import time


def replace(tmp, to, patience=10):
    """Move tmp over `to`, waiting out short locks. Returns the path that now holds the data."""
    end = time.time() + patience
    while True:
        try:
            os.replace(tmp, to)
            return to
        except PermissionError:
            if time.time() > end:
                break
            time.sleep(0.2)
    try:                                                 # often allowed where replacing is not
        shutil.copyfile(tmp, to)
        saved = to
    except OSError:                                      # keep the data under another name
        base, ext = os.path.splitext(to)
        saved = base + "-rescued" + ext
        shutil.copyfile(tmp, saved)
        print(f"WARNING: {to} is locked by another program, so this was saved as {saved}", flush=True)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return saved
