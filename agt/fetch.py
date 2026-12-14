"""Fetch the source artifacts named by a published provenance manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from agt.geo import fingerprint, report

HOSTS = {"jeodpp.jrc.ec.europa.eu", "www.geoboundaries.org",
         "archive-api.open-meteo.com", "gws-access.jasmin.ac.uk"}


def fetch(item, directory):
    url, name = item["url"], item["file"]
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in HOSTS or Path(name).name != name:
        raise ValueError(f"Unexpected source URL or filename: {url}")
    destination = directory / name
    mutable = item.get("mutable_api_response", False)
    if destination.exists():
        if mutable or fingerprint(destination) == item["sha256"]:
            return
        raise ValueError(f"Existing file differs from the source manifest: {destination}")
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=directory, delete=False) as file:
        temporary = Path(file.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "AGT-portfolio-reproducibility/1.0"}), timeout=90) as response:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    file.write(block)
                    digest.update(block)
            if not mutable and digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Source digest changed: {url}")
            file.flush()
            destination.hardlink_to(temporary)
        finally:
            temporary.unlink()
    print(name, flush=True)


def run(path, directory):
    config = json.loads(path.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    if "weather" in config:
        items = [*config["weather"], config["population"], config["boundaries"]]
    else:
        items = config["source"]
    for item in items:
        fetch(item, directory)
    if "boundary_metadata" in config and not (directory / "boundary.html").exists():
        report(directory / "boundary.html", config["boundary_metadata"])
    if "frame" in config and not (directory / "selection.json").exists():
        report(directory / "selection.json", sorted({
            item["file"].partition(".")[0] for item in items
        }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest, args.out)
