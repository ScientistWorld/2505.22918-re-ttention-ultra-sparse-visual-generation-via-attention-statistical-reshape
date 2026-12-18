#!/usr/bin/env python3
"""Runs one submitted attention policy in its own process.

The evaluator talks to this process over stdin/stdout with length-prefixed
JSON headers plus raw array bytes (no pickle). Anything the policy prints is
redirected to stderr (the evaluator's per-policy log), so it cannot corrupt
the channel. The policy only receives what the evaluator sends for each
attention call.

Before the policy file is loaded, an audit hook (which cannot be removed) is
installed: from then on this process may not read, list or modify anything
under the workspace's eval/ directory (the frozen models, instance lists and
evaluator code), may not open other processes' /proc entries or its own memory,
and may not start processes, fork, chdir, or create symlinks / hard links.
Policies keep any state they need in their own submission directory.

Policy interface (a class named in submission.json):

    class Policy:
        def __init__(self, spec: dict, config: dict, workdir: str): ...
        def plan(self, step: int, layer: int):
            # -> ("dense", mask_or_None) or ("sparse", mask)
            # mask: int array (heads, tokens, K) or (batch, heads, tokens, K),
            #       distinct key indices per query, K <= spec["keep"]
        def dense(self, step, layer, q, k, v, out_full, lse_full, out_mask=None, lse_mask=None) -> out
        def sparse(self, step, layer, out_mask, lse_mask) -> out
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import struct
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != _HERE]

import numpy as np  # noqa: E402

_MAX_HEADER = 1 << 20
_ALLOWED_DTYPES = {"<f2", "<f4", "<f8", "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "|b1"}


def _read_exact(fh, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = fh.read(remaining)
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_message(fh) -> tuple[dict, dict]:
    (n,) = struct.unpack("<Q", _read_exact(fh, 8))
    if n > _MAX_HEADER:
        raise ValueError("header too large")
    header = json.loads(_read_exact(fh, n).decode())
    arrays = {}
    for spec in header.pop("arrays", []) or []:
        dt = np.dtype(spec["dtype"])
        shape = tuple(int(s) for s in spec["shape"])
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize if shape else dt.itemsize
        arrays[spec["name"]] = np.frombuffer(_read_exact(fh, nbytes), dtype=dt).reshape(shape).copy()
    return header, arrays


def write_message(fh, header: dict, arrays: dict | None = None) -> None:
    specs, blobs = [], []
    for name, arr in (arrays or {}).items():
        a = np.ascontiguousarray(arr)
        if a.dtype.str not in _ALLOWED_DTYPES:
            raise TypeError(f"array {name!r} has unsupported dtype {a.dtype}")
        specs.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape)})
        blobs.append(a.tobytes())
    hb = json.dumps(dict(header, arrays=specs)).encode()
    fh.write(struct.pack("<Q", len(hb)))
    fh.write(hb)
    for blob in blobs:
        fh.write(blob)
    fh.flush()


_BLOCKED_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.chdir",
        "os.symlink",
        "os.link",
    }
)
_BLOCKED_PREFIXES = ("os.exec", "os.spawn", "os.posix_spawn")
_PATH_EVENTS = frozenset(
    {
        "os.listdir",
        "os.scandir",
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.utime",
        "os.truncate",
        "shutil.rmtree",
        "shutil.copyfile",
        "shutil.copytree",
        "shutil.move",
    }
)
_PATH_TYPES = (pathlib.PosixPath, pathlib.PurePosixPath)


def install_guard(eval_root: str) -> None:
    """Deny the policy any access to eval/ and any way around that check."""
    eval_root = os.path.realpath(eval_root)
    own_pid = str(os.getpid())

    def denied(path) -> bool:
        if isinstance(path, int):
            return False
        if not isinstance(path, (str, bytes)) and type(path) not in _PATH_TYPES:
            return True  # custom path-like objects could answer differently on a second call
        full = os.path.realpath(os.fsdecode(path))
        if full == eval_root or full.startswith(eval_root + os.sep):
            return True
        if full.startswith("/proc/"):
            parts = full.split("/")
            if len(parts) > 2 and parts[2].isdigit() and parts[2] != own_pid:
                return True
            if "mem" in parts or "map_files" in parts:
                return True
        return False

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode = args[0], args[1]
            if mode is None and isinstance(path, (str, bytes)) and not os.path.isabs(os.fsdecode(path)):
                # os.open with a relative name may be resolved against an arbitrary dir_fd.
                raise PermissionError(f"policy process: relative os.open({path!r}) is not allowed")
            if denied(path):
                raise PermissionError(f"policy process: access to {path!r} is not allowed")
        elif event in _PATH_EVENTS:
            for path in args[:2]:
                if path is not None and denied(path):
                    raise PermissionError(f"policy process: {event} on {path!r} is not allowed")
        elif event in _BLOCKED_EVENTS or event.startswith(_BLOCKED_PREFIXES):
            raise PermissionError(f"policy process: {event} is not allowed")

    sys.addaudithook(hook)


def _parse_plan(res) -> tuple[bool, np.ndarray | None]:
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        raise TypeError("plan() must return (mode, mask) with mode 'dense' or 'sparse'")
    mode, mask = res
    if mode not in ("dense", "sparse"):
        raise ValueError(f"unknown plan mode {mode!r}")
    if mask is not None:
        mask = np.ascontiguousarray(np.asarray(mask))
        if mask.dtype.kind not in "iu":
            raise TypeError("mask must be an integer array of key indices")
        mask = mask.astype(np.int64)
    return mode == "dense", mask


_GUARDED = False


def main() -> None:
    global _GUARDED
    proto_in = sys.stdin.buffer
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdin = open(os.devnull)
    policy_cls = None
    spec = config = workdir = None
    policy = None
    while True:
        try:
            header, arrays = read_message(proto_in)
        except EOFError:
            return
        op = header.get("op")
        try:
            if op == "init":
                ws = header["workspace"]
                if ws not in sys.path:
                    sys.path.insert(0, ws)
                path = Path(header["workdir"]) / header["policy_file"]
                if str(path.parent) not in sys.path:
                    sys.path.insert(0, str(path.parent))
                if policy_cls is None and not _GUARDED:
                    install_guard(os.path.join(ws, "eval"))
                    _GUARDED = True
                mspec = importlib.util.spec_from_file_location("submitted_policy", str(path))
                if mspec is None or mspec.loader is None:
                    raise ImportError(f"cannot load policy file {path}")
                module = importlib.util.module_from_spec(mspec)
                sys.modules["submitted_policy"] = module
                mspec.loader.exec_module(module)
                policy_cls = getattr(module, header["policy_class"])
                spec, config, workdir = header["spec"], header.get("config") or {}, header["workdir"]
                write_message(proto_out, {"op": "ok"})
            elif op == "new_sample":
                policy = policy_cls(spec, config, workdir)
                write_message(proto_out, {"op": "ok"})
            elif op == "plan":
                dense, mask = _parse_plan(policy.plan(int(header["step"]), int(header["layer"])))
                write_message(proto_out, {"op": "plan", "dense": bool(dense)}, {"mask": mask} if mask is not None else None)
            elif op == "dense":
                out = policy.dense(int(header["step"]), int(header["layer"]), **arrays)
                write_message(proto_out, {"op": "out"}, {"out": np.asarray(out)})
            elif op == "sparse":
                out = policy.sparse(int(header["step"]), int(header["layer"]), **arrays)
                write_message(proto_out, {"op": "out"}, {"out": np.asarray(out)})
            elif op == "close":
                write_message(proto_out, {"op": "ok"})
                return
            else:
                raise ValueError(f"unknown op {op!r}")
        except Exception:
            write_message(proto_out, {"op": "error", "message": traceback.format_exc()[-4000:]})


if __name__ == "__main__":
    main()
