"""Download the UCI Heart Disease data (four centres) into data/heart/.

Dataset: Janosi A, Steinbrunn W, Pfisterer M, Detrano R. Heart Disease. UCI Machine Learning
Repository, 1989. doi:10.24432/C52P4X. Licence: CC BY 4.0 (attribution required). The files are
not redistributed with extgap; this script fetches them from the UCI repository.
"""

from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
SHA256 = "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc"
FILES = ["processed.cleveland.data", "processed.hungarian.data", "processed.switzerland.data", "processed.va.data", "heart-disease.names"]


def main(out: str = "data/heart") -> int:
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}\nLicence: CC BY 4.0 - cite doi:10.24432/C52P4X")
    with urllib.request.urlopen(URL, timeout=120) as r:  # noqa: S310 (fixed https URL)
        blob = r.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != SHA256:
        print(f"warning: sha256 {digest} differs from the version used for the published results ({SHA256})", file=sys.stderr)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for f in FILES:
            (dest / f).write_bytes(z.read(f))
    print(f"Wrote {len(FILES)} files to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
