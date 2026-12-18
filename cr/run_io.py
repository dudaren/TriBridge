"""Checkpoint I/O for the sequential experiment runners."""
import json
import zipfile
import zlib

import numpy as np


def complete(path, *, need_npz=True, args=None):
    """Reject interrupted writes, including files produced by older runners."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or not record.get("channels"):
            return False
        if args is not None and record.get("args") != args:
            raise SystemExit(f"Different arguments for {path}. Use a fresh output directory.")
        if need_npz:
            with zipfile.ZipFile(path.with_suffix(".npz")) as archive:
                return bool(archive.namelist()) and archive.testzip() is None
        return True
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError,
            zipfile.BadZipFile, EOFError, zlib.error):
        return False


def save(path, record, arrays=None):
    """Publish the JSON completion marker only after all arrays are in place."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    if arrays is not None:
        if not arrays:
            raise ValueError(f"Missing arrays for {path}")
        data = path.with_suffix(".npz.tmp")
        with data.open("wb") as f:
            np.savez_compressed(f, **arrays)
        # Invalidate an incomplete legacy checkpoint before replacing its arrays.
        path.unlink(missing_ok=True)
        data.replace(path.with_suffix(".npz"))
    tmp.replace(path)
