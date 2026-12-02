"""Download NASA C-MAPSS into data/raw/CMAPSS and verify every file's checksum.

Usage:
    python scripts/download_cmapss.py                 # download from NASA's PCoE mirror
    python scripts/download_cmapss.py --from archive/CMaps   # copy an existing local copy

The dataset is public (NASA Prognostics Center of Excellence) but not
redistributed in this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify(dest: Path) -> list[str]:
    """Return the names of missing or corrupted files."""
    bad = []
    for name, digest in SHA256.items():
        path = dest / name
        if not path.exists() or sha256(path.read_bytes()) != digest:
            bad.append(name)
    return bad


def download(dest: Path) -> None:
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:  # noqa: S310 - fixed https URL
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    inner_name = next(n for n in outer.namelist() if n.endswith("CMAPSSData.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    for name in (*SHA256, "readme.txt"):
        (dest / name).write_bytes(inner.read(name))


def copy_local(src: Path, dest: Path) -> None:
    for name in (*SHA256, "readme.txt"):
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default="data/raw/CMAPSS")
    parser.add_argument("--from", dest="source", default=None,
                        help="copy from a local folder instead of downloading")
    args = parser.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not verify(dest):
        print(f"C-MAPSS already present and verified in {dest}")
        return 0
    if args.source:
        copy_local(Path(args.source), dest)
    else:
        download(dest)
    bad = verify(dest)
    if bad:
        print(f"Checksum mismatch or missing files: {bad}", file=sys.stderr)
        return 1
    print(f"C-MAPSS ready in {dest} (12 files verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
