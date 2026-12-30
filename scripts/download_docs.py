"""Downloads the six regulations as PDFs into data/pdfs/.

They come from the EU Official Journal (Publications Office), which republishes
the UNECE texts verbatim; the UNECE site sits behind a bot wall for scripts.
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402


def main() -> None:
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    docs = json.loads(config.DOCS_FILE.read_text(encoding="utf-8"))
    for doc in docs:
        target = config.PDF_DIR / doc["pdf"]
        if target.exists() and target.stat().st_size > 10_000:
            print(f"{doc['id']}: already there ({target.stat().st_size // 1024} KB)")
            continue
        urls = [doc["url"]] + ([doc["mirror_url"]] if doc.get("mirror_url") else [])
        last_error = None
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "unece-rag-demo/1.0"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(target, "wb") as fh:
                    fh.write(resp.read())
                break
            except Exception as error:  # the UNECE site blocks scripted downloads
                last_error = error
        else:
            raise SystemExit(f"could not download {doc['id']}: {last_error}")
        print(f"{doc['id']}: {target.stat().st_size // 1024} KB -> {target}")


if __name__ == "__main__":
    main()
