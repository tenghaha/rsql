"""Download Qwen2.5-Coder weights from ModelScope (resumable, size-verified).

huggingface.co is unreachable from this host and ``hf-mirror.com`` measured ~186 KB/s,
while ``www.modelscope.cn/models/<repo>/resolve/master/<file>`` measured 3.5-5.3 MB/s.
The downloader therefore talks to ModelScope's public REST API directly and keeps a
``MANIFEST.json`` so ``scripts/check_env.py`` can verify the local copy without network.

Usage::

    conda run -n rsql python scripts/download_models.py --models 3b,1.5b
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsql import paths  # noqa: E402

API = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files"
RESOLVE = "https://www.modelscope.cn/models/{repo}/resolve/master/{file}"

MODELS = {
    "3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
}

_SKIP_SUFFIX = (".gitattributes",)


def list_files(repo: str, session: requests.Session, retries: int = 3) -> list[dict]:
    url = API.format(repo=repo)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(url, params={"Revision": "master"}, timeout=60)
            response.raise_for_status()
            payload = response.json()
            files = ((payload.get("Data") or {}).get("Files")) or []
            return [f for f in files if not f["Name"].endswith(_SKIP_SUFFIX)]
        except Exception as exc:  # noqa: BLE001 - transient network
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"cannot list {repo}: {last}")


def download_file(repo: str, name: str, size: int, dest: str, session: requests.Session,
                  chunk: int = 1 << 20, retries: int = 5) -> int:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have == size and size > 0:
        print(f"  [skip] {name} ({size} bytes)")
        return size
    if have > size:  # corrupt partial file
        have = 0
        os.remove(dest)
    url = RESOLVE.format(repo=repo, file=name)
    for attempt in range(retries):
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with session.get(url, headers=headers, stream=True, timeout=120) as response:
                response.raise_for_status()
                mode = "ab" if have else "wb"
                started = time.time()
                written = have
                with open(dest, mode) as fh:
                    for block in response.iter_content(chunk_size=chunk):
                        if not block:
                            continue
                        fh.write(block)
                        written += len(block)
                        if size and written % (64 * chunk) < chunk:
                            rate = written / max(1e-6, time.time() - started) / 1e6
                            pct = 100.0 * written / max(1, size)
                            print(f"    {name}: {pct:5.1f}%  {written/1e6:7.1f} MB  {rate:5.2f} MB/s")
            if size and os.path.getsize(dest) != size:
                raise RuntimeError(f"size mismatch {os.path.getsize(dest)} != {size}")
            return os.path.getsize(dest)
        except Exception as exc:  # noqa: BLE001 - resume from current offset
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            print(f"  [retry {attempt + 1}/{retries}] {name}: {exc} (have {have})")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed to download {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="3b,1.5b", help="comma separated: 3b,1.5b")
    parser.add_argument("--out", default=os.path.join(paths.MODELS_DIR))
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    session = requests.Session()
    session.headers.update({"User-Agent": "reasoning-sql/0.1"})
    wanted = [name.strip().lower() for name in args.models.split(",") if name.strip()]

    for key in wanted:
        if key not in MODELS:
            raise SystemExit(f"unknown model key {key!r}; known: {sorted(MODELS)}")
        repo = MODELS[key]
        target = os.path.join(args.out, repo.split("/")[-1])
        print(f"== {repo} -> {target}")
        files = list_files(repo, session, retries=args.retries)
        manifest = {"repo": repo, "source": "modelscope", "files": {}, "downloaded": []}
        total = sum(int(f.get("Size") or 0) for f in files)
        print(f"   {len(files)} files, {total/1e9:.2f} GB")
        for entry in files:
            name = entry["Name"]
            size = int(entry.get("Size") or 0)
            manifest["files"][name] = size
            dest = os.path.join(target, name.replace("/", os.sep))
            download_file(repo, name, size, dest, session, retries=args.retries)
            manifest["downloaded"].append(name)
        manifest["completed"] = True
        with open(os.path.join(target, "MANIFEST.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        print(f"== done {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
