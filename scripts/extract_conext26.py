"""Read the CoNEXT '26 pickles (Zenodo 23677824) in a restricted and memory-efficient way.

Security: only known numpy/pandas classes may appear; DataFrame and BlockManager are replaced by stand-in classes,
so no code from the file is executed. Memory: once a run has been processed, its large memo entries are cleared.
Usage: python -I scripts/extract_conext26.py <trip.tar.gz> <output folder> [--peek N]
"""
import pickle
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from numpy._core.multiarray import _reconstruct

KEEP = re.compile(r"^(Operator|Phone_num|Timestamp|Lat|Lon|GPS Speed.*|Event Technology.*|"
                  r".*Throughput.*|5G KPI PCell RF Serving (SS-RSRP|SS-RSRQ|SS-SINR|PCI).*|5G KPI PCell RF (Band|PCI).*|"
                  r"LTE KPI PCell Serving (RSRP|RSRQ|SINR|PCI|EARFCN|Cell Identity).*|LTE KPI PCell.*(PCI|RSRP|RSRQ|SINR|RSSI).*|.*RTT.*|.*[Pp]ing.*)$")


class Cleared:
    pass


class Memo(list):                               # sequential memo: 8 bytes per entry, far cheaper than a dict
    def __setitem__(self, i, v):
        self.append(v) if i == len(self) else super().__setitem__(i, v)


def memory_gb():
    """Commit memory of this process (Windows), used as an emergency brake so that other processes on the computer are not disturbed."""
    import ctypes
    from ctypes import wintypes as w
    class P(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("f", w.DWORD)] + [(f"s{i}", ctypes.c_size_t) for i in range(8)]
    c = P(); c.cb = ctypes.sizeof(c)
    k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = w.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
    if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError("could not read the memory usage")
    return c.s6 / 1e9


class Axis:                                     # stand-in for Index / RangeIndex
    def __init__(self, v): self.v = v


def new_index(cls, d):
    return Axis(d.get("data", d))


class Mgr:
    def __init__(self, blocks, axes): self.blocks, self.axes = blocks, axes


class Frame:
    sink = None
    keep = {}                                   # the array of column names is shared by several runs

    def __setstate__(self, st):
        m = st["_mgr"]
        Frame.keep[id(m.axes[0].v)] = m.axes[0].v
        cols = [str(c) for c in m.axes[0].v]
        out = {}
        for vals, loc in m.blocks:
            loc = range(*loc.indices(len(cols))) if isinstance(loc, slice) else loc
            for i, c in zip(loc, range(len(vals))):
                if KEEP.match(cols[i]):
                    out[cols[i]] = np.array(vals[c], copy=True)
        Frame.sink(cols, out)


OK = {("pandas.core.frame", "DataFrame"): Frame, ("pandas.core.internals.managers", "BlockManager"): Mgr,
      ("pandas._libs.internals", "_unpickle_block"): lambda v, p, n: (v, p),
      ("numpy.core.multiarray", "_reconstruct"): _reconstruct, ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
      ("pandas.core.indexes.base", "_new_Index"): new_index, ("pandas.core.indexes.base", "Index"): "Index",
      ("pandas.core.indexes.range", "RangeIndex"): "RangeIndex", ("builtins", "slice"): slice,
      ("datetime", "time"): lambda *a: None}     # clock-time columns in trip4; unused, so replaced by None


class Safe(pickle._Unpickler):            # pure-Python version: the memo is a plain dict that can be emptied
    def find_class(self, mod, name):
        if (mod, name) not in OK:
            raise pickle.UnpicklingError(f"class not allowed:{mod}.{name}")
        return OK[mod, name]


class Stop(Exception):
    pass


def main():
    src, dst = sys.argv[1], Path(sys.argv[2])
    peek = int(sys.argv[4]) if "--peek" in sys.argv else None
    dst.mkdir(parents=True, exist_ok=True)
    tf = tarfile.open(src, "r|gz")
    u = Safe(tf.extractfile(tf.next()))
    u.memo = Memo()
    n, done, seen, t0 = [0], [0], Counter(), time.time()

    def sink(cols, out):
        seen.update(cols)
        d = pd.DataFrame(out)
        for c in d.columns:
            if d[c].dtype == object:
                if d[c].map(lambda x: x is Cleared).any():
                    raise RuntimeError(f"run {n[0]} column{c}: refers to a memo entry that has already been cleared")
                num = pd.to_numeric(d[c], errors="coerce")
                d[c] = num if num.notna().sum() == d[c].notna().sum() else d[c].map(lambda x: None if x is None or x != x else str(x))
        if peek is None:
            d.to_parquet(dst / f"run_{n[0]:05d}.parquet")
        else:
            print(n[0], len(cols), d.shape, d["Operator"].iloc[0], round(d.Timestamp.min(), 1), round(d.Timestamp.max() - d.Timestamp.min(), 1), flush=True)
        n[0] += 1
        for k in range(done[0], len(u.memo)):       # replace large entries with a marker; a later reference to them fails loudly
            o = u.memo[k]
            big = (isinstance(o, np.ndarray) and o.nbytes > 20000 or isinstance(o, (bytes, list, dict)) and len(o) > 1000
                   or isinstance(o, (Mgr, Frame)) or isinstance(o, tuple) and any(isinstance(e, (np.ndarray, tuple, list, bytes)) for e in o)
                   or isinstance(o, (bytes, list, dict)) or isinstance(o, str) and o not in seen and any(ch.isdigit() for ch in o)
                   and (len(o) > 24 or any(ch in ":./{" for ch in o)))
            if k > 0 and big and id(o) not in Frame.keep:
                u.memo[k] = Cleared
        done[0] = len(u.memo)
        if n[0] % 100 == 0:
            g = memory_gb()
            print(n[0], "run", round(time.time() - t0), "s", round(g, 2), "GB", flush=True)
            if g > 4:
                raise MemoryError("4 GB limit exceeded, stopped")
        if peek is not None and n[0] >= peek:
            print("\n".join(sorted(c for c in seen if KEEP.match(c)))); print(len(seen)); print([c for c in sorted(seen) if not KEEP.match(c) and not c.startswith(("5G KPI SCell", "LTE KPI SCell"))])
            raise Stop
    Frame.sink = staticmethod(sink)
    try:
        u.load()
    except Stop:
        return
    pd.Series(seen).sort_index().to_csv(dst / "_columns.csv")
    print("done", n[0], "run", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
