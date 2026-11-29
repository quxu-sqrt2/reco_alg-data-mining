"""Download the exact public 0.8B base used by the Goodreads LoRA adapter."""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download_goodreads_weights import sha256


def main():
    repository = "StartLuxAI/StartLux-Decision-0.8B"
    api = f"https://www.modelscope.cn/api/v1/models/{repository}/repo/files?Revision=master&Recursive=true"
    entries = json.load(urllib.request.urlopen(api, timeout=60))["Data"]["Files"]
    entries = [e for e in entries if e["Type"] == "blob"
               and not e["Path"].startswith("assets/") and e["Path"] != ".gitattributes"]
    root = Path("outputs/models/StartLux-Decision-0.8B")

    def download(entry):
        target = root / entry["Path"]
        if not (target.exists() and sha256(target) == entry["Sha256"]):
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://www.modelscope.cn/models/{repository}/resolve/{entry['Revision']}/" + urllib.parse.quote(entry["Path"], safe="/")
            partial = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
            if partial.stat().st_size != entry["Size"] or sha256(partial) != entry["Sha256"]:
                raise ValueError(f"Size/SHA256 mismatch: {entry['Path']}")
            partial.replace(target)
        print(f"verified {entry['Path']}", flush=True)
        return {"path": entry["Path"], "revision": entry["Revision"],
                "sha256": entry["Sha256"], "bytes": entry["Size"]}

    with ThreadPoolExecutor(max_workers=3) as executor:
        files = list(executor.map(download, entries))
    (root / "download_manifest.json").write_text(json.dumps({"repository": repository, "files": files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
