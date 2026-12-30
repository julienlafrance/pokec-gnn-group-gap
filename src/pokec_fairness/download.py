"""Download a Pokec subset from the FairGNN repository, at a pinned commit, and check its SHA-256."""

import hashlib
import urllib.request
from pathlib import Path

from pokec_fairness.data import DatasetSpec

FAIRGNN_COMMIT = "13cdca7627d7779a2396299cdc8edd3a790db7cc"
BASE_URL = f"https://raw.githubusercontent.com/EnyanDai/FairGNN/{FAIRGNN_COMMIT}/dataset/pokec"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(spec: DatasetSpec, directory: Path, base_url: str = BASE_URL) -> None:
    """Fetch the files of ``spec`` into ``directory``; keep files whose checksum already matches."""
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in ((spec.nodes_file, spec.nodes_sha256), (spec.edges_file, spec.edges_sha256)):
        path = directory / filename
        if path.exists() and sha256(path) == expected:
            print(f"{path}: already there, checksum ok")
            continue
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(f"{base_url}/{filename}", partial)
        actual = sha256(partial)
        if actual != expected:
            partial.unlink()
            raise ValueError(f"{filename}: expected SHA-256 {expected}, got {actual}")
        partial.replace(path)
        print(f"{path}: downloaded, checksum ok")
