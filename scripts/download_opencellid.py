"""Download the OpenCelliD file for Turkey (MCC 286).

Usage:  set OPENCELLID_TOKEN in .env (or the environment), then
        python scripts/download_opencellid.py
"""
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

from gapmap.config import REPO_ROOT, load_config
from gapmap.opencellid import download_url, read_cells


def _token() -> str:
    load_dotenv(REPO_ROOT / ".env")
    tok = os.getenv("OPENCELLID_TOKEN")
    if not tok or tok == "your_token_here":
        raise SystemExit("OPENCELLID_TOKEN is not set – get a free token at opencellid.org")
    return tok.strip()


def main() -> None:
    cfg = load_config()
    c = cfg["opencellid"]
    out = cfg["paths"]["raw"] / f"opencellid_{c['mcc']}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        print(f"Using existing file {out} (delete it to download again)")
    else:
        req = urllib.request.Request(
            download_url(_token(), c["mcc"]),
            headers={"User-Agent": "Mozilla/5.0 (GapMap research project)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(
                f"OpenCelliD returned HTTP {e.code}. Open the download URL in a browser "
                "with your token to see the reason (invalid token or daily limit)."
            )
        if data[:2] != b"\x1f\x8b":   # not a gzip file -> server sent an error message
            raise SystemExit(
                "OpenCelliD did not return a .gz file. Server said: "
                + data[:300].decode("utf-8", "replace")
            )
        out.write_bytes(data)

    cells = read_cells(out, c["mcc"], c["operators"], c["radios"])
    dst = cfg["paths"]["interim"] / "opencellid_tur.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(dst, index=False)
    print(cells.groupby(["operator", "radio"]).size().unstack(fill_value=0))
    print("->", dst)


if __name__ == "__main__":
    main()
