"""Download the datasets used by the project.

    uv run python -m scripts.download_data            # Chinook + Spider
    uv run python -m scripts.download_data --only chinook

What it does
  * Chinook (~1 MB): our development database (a music store: artists,
    albums, tracks, invoices, customers). Saved to data/dbs/chinook/chinook.sqlite.
  * Spider (~206 MB zip): the official release zip, which contains BOTH the
    questions + gold SQL (dev.json) AND the SQLite databases. We extract only
    what we need: dev.json, train_spider.json, tables.json and database/ (we skip test_database/).

Why the release zip and not the Hugging Face dataset `xlangai/spider`?
  The HF dataset has the same questions and gold SQL, but NOT the .sqlite
  files, and we need the databases to execute queries. Taking both from one
  archive guarantees questions and databases match. (Pulling the HF copy too
  would add the `datasets` library for no extra information.)

BIRD dev (~346 MB) is optional and is not downloaded by this script.

The script is idempotent: files that already exist are skipped, so re-running
it is safe. Use --force to download again.
"""

import argparse
import logging
import shutil
import sqlite3
import urllib.request
import zipfile
from contextlib import closing
from pathlib import Path

from app.config import get_settings
from app.logging_setup import new_run_id, setup_logging

logger = logging.getLogger(__name__)

CHINOOK_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite"
)
# Official Spider release, hosted on Google Drive (linked from yale-lily.github.io/spider).
# `confirm=t` skips Google's "file is too large to scan for viruses" page.
SPIDER_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
)
# The parts of the Spider zip we keep (paths relative to the folder holding dev.json).
# train_spider.json: the few-shot example pool (config 4). Spider's train and
# dev sets use DIFFERENT databases, so train examples can't leak dev answers.
SPIDER_KEEP = ("dev.json", "tables.json", "dev_gold.sql", "train_spider.json", "database/")


def download(url: str, dest: Path) -> None:
    """Stream a URL to a file, printing progress. Writes to *.part first so an
    interrupted download never looks like a finished one."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "text-to-sql-portfolio/0.1"})
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1024 * 1024):  # 1 MB at a time
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)  # atomic rename: the file only appears once complete
    logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)


def check_sqlite(path: Path) -> int:
    """Sanity check: the file opens as SQLite and has tables. Returns table count."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    if count == 0:
        raise RuntimeError(f"{path} has no tables; the download is probably broken.")
    return count


def get_chinook(force: bool) -> None:
    dest = get_settings().dbs_dir / "chinook" / "chinook.sqlite"
    if dest.exists() and not force:
        logger.info("Chinook already present at %s, skipping", dest)
    else:
        download(CHINOOK_URL, dest)
    logger.info("Chinook OK: %d tables", check_sqlite(dest))


def get_spider(force: bool) -> None:
    settings = get_settings()
    zip_path = settings.raw_dir / "spider_data.zip"
    out_dir = settings.spider_dir

    if (out_dir / "dev.json").exists() and (out_dir / "train_spider.json").exists() and not force:
        logger.info("Spider already extracted at %s, skipping", out_dir)
        return

    if not zip_path.exists() or force:
        try:
            download(SPIDER_URL, zip_path)
        except Exception:
            logger.exception("Spider download failed")
            print(
                "\nCould not download Spider automatically (Google Drive links sometimes change).\n"
                "Manual fallback: open https://yale-lily.github.io/spider, download the dataset zip,\n"
                f"save it as {zip_path}, then run this script again."
            )
            raise SystemExit(1)

    if not zipfile.is_zipfile(zip_path):
        # Usually means Google returned an HTML page instead of the file.
        raise RuntimeError(f"{zip_path} is not a valid zip. Delete it and re-run, or download manually.")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    with zipfile.ZipFile(zip_path) as zf:
        # Find the folder inside the zip that holds dev.json (e.g. "spider_data/").
        dev_json = next(n for n in zf.namelist() if n.endswith("dev.json") and "__MACOSX" not in n)
        prefix = dev_json[: -len("dev.json")]
        kept = 0
        for name in zf.namelist():
            rel = name[len(prefix):]
            if not name.startswith(prefix) or not rel.startswith(SPIDER_KEEP) or name.endswith("/"):
                continue
            if ".." in Path(rel).parts:  # never write outside out_dir ("zip slip")
                continue
            target = out_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            kept += 1
    n_dbs = len(list((out_dir / "database").glob("*/*.sqlite")))
    logger.info("Spider extracted: %d files, %d databases, into %s", kept, n_dbs, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["chinook", "spider"], help="download just one dataset")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    setup_logging()
    new_run_id()

    if args.only in (None, "chinook"):
        get_chinook(args.force)
    if args.only in (None, "spider"):
        get_spider(args.force)


if __name__ == "__main__":
    main()
