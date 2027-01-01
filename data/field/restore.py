"""Reassemble the original field archives locally using the Python standard library."""
import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVES = {
    "ForgeMind-EDP-Field-Logs.zip": (
        15,
        "9c4864d00b6a506c626120ef03da254bb480402b7580ce0cfaf255760fe00a6f",
    ),
    "ForgeMind-Industrial-Field-Data.zip": (
        11,
        "f3209cf5a6317954409d6fe5002f60d2aaad81bfe5c622b009c6569f100c0bba",
    ),
}
BARPI_NAME = "accidents-tous-req10905.csv"
BARPI_URL = (
    "https://static.data.gouv.fr/resources/mise-a-disposition-de-lintegralite-de-la-"
    "base-aria-analyse-recherche-et-information-sur-les-accidents-du-barpi/"
    "20261021-122404/" + BARPI_NAME
)
BARPI_SHA256 = "7c1e62869aa5f97f4441abf1904e8575d1150248365002a1dc8972e18903620b"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Existing files were preserved.")


def save_verified(temp, output, expected):
    verify(temp, expected)
    if output.exists():
        verify(output, expected)
    else:
        temp.rename(output)
    print(f"Verified {output}")


def restore(output, check_only):
    for name, (count, expected) in ARCHIVES.items():
        parts = [ROOT / "archives" / f"{name}.{i:03}" for i in range(1, count + 1)]
        if sorted((ROOT / "archives").glob(name + ".*")) != parts:
            raise ValueError(f"Expected exactly {count} parts for {name}. Check your checkout.")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            target = Path(tmp) / name
            with target.open("wb") as dest:
                for part in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, dest)
            if check_only:
                verify(target, expected)
                with zipfile.ZipFile(target) as archive:
                    bad = archive.testzip()
                    if bad:
                        raise ValueError(f"Invalid ZIP member {bad}")
                print(f"Verified {name} ({count} parts)")
            else:
                save_verified(target, output / name, expected)


def download_barpi(output):
    # Standalone publisher export. Never include in version control or training.
    target = output / BARPI_NAME
    if target.exists():
        verify(target, BARPI_SHA256)
        print(f"Verified {target}")
        return
    print("BARPI / ARIA. Non-commercial reference only. Retain attribution.")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp = Path(tmp) / BARPI_NAME
        with urllib.request.urlopen(BARPI_URL, timeout=120) as response, temp.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        save_verified(temp, target, BARPI_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check both ZIPs and discard temporary files")
    mode.add_argument("--barpi", action="store_true", help="Download only the standalone non-commercial BARPI reference")
    args = parser.parse_args()
    output = ROOT / "local"
    if not args.check:
        output.mkdir(exist_ok=True)
    if args.barpi:
        download_barpi(output)
    else:
        restore(None if args.check else output, args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(f"Field data verification stopped. {exc}")
