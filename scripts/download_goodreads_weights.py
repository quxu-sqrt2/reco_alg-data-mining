"""Download the published Goodreads factors and L2 adapter with SHA256 checks."""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    tasks = []
    for repository in ("goodreads-graph-ensemble", "goodreads-pairwise-l2"):
        api = f"https://www.modelscope.cn/api/v1/models/DAN666/{repository}/repo/files?Revision=master&Recursive=true"
        with urllib.request.urlopen(api, timeout=60) as response:
            files = json.load(response)["Data"]["Files"]
        for entry in files:
            source = entry["Path"]
            if entry["Type"] != "blob":
                continue
            if repository == "goodreads-graph-ensemble":
                if source.endswith(".npz"):
                    target = Path("outputs/graph_runs", source[:-4], "factors.npz")
                elif source.endswith(".training.json"):
                    target = Path("outputs/graph_runs", source[:-14], "training.json")
                else:
                    continue
            else:
                if not source.startswith("adapter_ep0/"):
                    continue
                target = Path("outputs/pairwise_l2", source)
            tasks.append((repository, entry, target))

    def download(task):
        repository, entry, target = task
        expected = entry["Sha256"]
        if target.exists() and sha256(target) == expected:
            return {"repository": repository, "source": entry["Path"],
                    "local_path": target.as_posix(), "sha256": expected, "bytes": target.stat().st_size}
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.modelscope.cn/models/DAN666/{repository}/resolve/master/" + urllib.parse.quote(entry["Path"], safe="/")
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
        if partial.stat().st_size != entry["Size"] or sha256(partial) != expected:
            raise ValueError(f"Downloaded file failed size/SHA256 verification: {entry['Path']}")
        partial.replace(target)
        print(f"verified {target.as_posix()}", flush=True)
        return {"repository": repository, "source": entry["Path"],
                "local_path": target.as_posix(), "sha256": expected, "bytes": entry["Size"]}

    with ThreadPoolExecutor(max_workers=3) as executor:
        verified = list(executor.map(download, tasks))
    manifest = {"publisher": "DAN666", "files": verified}
    Path("outputs/downloaded_weights.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified {len(verified)} files; adapter requires its separate base model.", flush=True)


if __name__ == "__main__":
    main()
