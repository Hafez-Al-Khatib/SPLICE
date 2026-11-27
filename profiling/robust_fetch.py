#!/usr/bin/env python3
"""Resume-on-every-drop downloader for public Hugging Face model repos (flaky / slow links).

huggingface_hub aborts an attempt when a connection drops mid-file; on a link that breaks every
few MB that never finishes.  This fetcher downloads each allowed file of a pinned revision with
HTTP Range requests, appends to ``<file>.part`` and resumes immediately after any error, then
verifies size + sha256 (LFS files) against the Hub metadata before renaming into place.
No auth token is sent (public repos only).  Files land in a plain directory usable as a local
model path:  ~/.cache/splice_models/<repo_id with '/' -> '--'>/

Usage:
  python -I profiling/robust_fetch.py ibm-granite/granite-3.1-1b-a400m-base [--deadline-hours 7]
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
import time
from pathlib import Path

ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "tokenizer*"]
DENY = ["*.py", "*.bin", "*.pt", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5", "original/*"]
ROOT = Path.home() / ".cache" / "splice_models"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wanted(name: str) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in ALLOW) and not any(fnmatch.fnmatch(name, p) for p in DENY)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_file(sess, url: str, dest: Path, size: int | None, deadline: float, chunk: int = 1 << 20) -> bool:
    part = dest.with_name(dest.name + ".part")
    errors = 0
    t_last = time.time()
    while time.time() < deadline:
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with sess.get(url, headers=headers, stream=True, timeout=(20, 60), allow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                if have and r.status_code != 206:
                    log(f"  server ignored Range (HTTP {r.status_code}); restarting {dest.name}")
                    part.unlink(missing_ok=True)
                    continue
                r.raise_for_status()
                with open(part, "ab") as f:
                    for buf in r.iter_content(chunk_size=chunk):
                        if buf:
                            f.write(buf)
                        if time.time() - t_last > 300:  # also report during long, healthy streams
                            log(f"  {dest.name}: {f.tell()/1e6:.1f}/{(size or 0)/1e6:.1f} MB")
                            t_last = time.time()
                        if time.time() > deadline:
                            break
            if size is None:
                break
        except Exception as e:  # connection drops, DNS hiccups, timeouts: resume
            errors += 1
            if errors % 25 == 1:
                got = part.stat().st_size if part.exists() else 0
                log(f"  {dest.name}: {type(e).__name__} (#{errors}); {got/1e6:.1f}/{(size or 0)/1e6:.1f} MB; resuming")
            time.sleep(min(10, 1 + errors % 5))
        if time.time() - t_last > 300:
            got = part.stat().st_size if part.exists() else 0
            log(f"  {dest.name}: {got/1e6:.1f}/{(size or 0)/1e6:.1f} MB")
            t_last = time.time()
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have != size:
        return False
    part.replace(dest)
    return True


def bytes_on_disk(out: Path, files) -> int:
    """Bytes present for the wanted files: finished files plus partial ``.part`` files."""
    n = 0
    for s in files:
        dest = out / s.rfilename
        part = dest.with_name(dest.name + ".part")
        if dest.exists():
            n += dest.stat().st_size
        elif part.exists():
            n += part.stat().st_size
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--deadline-hours", type=float, default=8.0)
    args = ap.parse_args(argv)
    import requests
    from huggingface_hub import HfApi

    info = HfApi().model_info(args.repo_id, revision=args.revision, files_metadata=True)
    rev = info.sha
    out = ROOT / args.repo_id.replace("/", "--")
    out.mkdir(parents=True, exist_ok=True)
    files = [s for s in info.siblings if wanted(s.rfilename)]
    total = sum(s.size or 0 for s in files)
    have0 = bytes_on_disk(out, files)
    log(f"{args.repo_id}@{rev[:12]}: {len(files)} files, {total/1e9:.2f} GB -> {out}"
        + (f" ({have0/1e9:.2f} GB already on disk)" if have0 else ""))
    deadline = time.time() + args.deadline_hours * 3600
    sess = requests.Session()
    sess.headers["User-Agent"] = "splice-robust-fetch/1"
    t0 = time.time()
    ok_all = True
    for s in sorted(files, key=lambda s: s.size or 0):
        dest = out / s.rfilename
        dest.parent.mkdir(parents=True, exist_ok=True)
        expect = s.lfs.sha256 if s.lfs else None
        if expect is None and s.rfilename.endswith(".safetensors"):
            # Xet-backed files may carry no LFS metadata in the API; the resolve endpoint's
            # X-Linked-ETag header is the file's sha256.
            try:
                hd = sess.head(f"https://huggingface.co/{args.repo_id}/resolve/{rev}/{s.rfilename}",
                               allow_redirects=False, timeout=30)
                etag = hd.headers.get("X-Linked-ETag", "").strip('"')
                expect = etag if len(etag) == 64 else None
            except Exception:
                expect = None
        if dest.exists() and dest.stat().st_size == (s.size or 0) and (expect is None or sha256(dest) == expect):
            log(f"  {s.rfilename}: present")
            continue
        url = f"https://huggingface.co/{args.repo_id}/resolve/{rev}/{s.rfilename}"
        ok = fetch_file(sess, url, dest, s.size, deadline)
        if ok and expect:
            ok = sha256(dest) == expect
            log(f"  {s.rfilename}: sha256 {'OK' if ok else 'MISMATCH'}")
            if not ok:
                dest.unlink(missing_ok=True)
        log(f"  {s.rfilename}: {'done' if ok else 'INCOMPLETE'} ({(s.size or 0)/1e6:.1f} MB)")
        ok_all &= ok
    dt = time.time() - t0
    have = bytes_on_disk(out, files)
    got = max(0, have - have0)  # bytes fetched by this run (not the repo size)
    (out / "splice_fetch.json").write_text(json.dumps({"repo_id": args.repo_id, "revision": rev, "complete": ok_all,
                                                       "bytes_total": total, "bytes_on_disk": have,
                                                       "bytes_this_run": got, "seconds": round(dt, 1)}, indent=1))
    log(f"{'COMPLETE' if ok_all else 'INCOMPLETE'}: {have/1e9:.2f} of {total/1e9:.2f} GB on disk; "
        f"{got/1e6:.1f} MB fetched in {dt/60:.1f} min ({got/1e6/max(dt, 1):.3f} MB/s avg)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
