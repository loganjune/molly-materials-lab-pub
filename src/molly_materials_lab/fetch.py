"""Fetch the exact LiPS-25 files used by Molly's materials benchmark."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


UPSTREAM_COMMIT = "78c7bfa8519b5b40976aa3c779b198be6d482308"
RAW_ROOT = f"https://raw.githubusercontent.com/nfragapane/lips-25/{UPSTREAM_COMMIT}"


@dataclass(frozen=True)
class Artifact:
    source_path: str
    destination: Path
    sha256: str
    group: str

    @property
    def url(self) -> str:
        return f"{RAW_ROOT}/{self.source_path}"


ARTIFACTS = (
    Artifact(
        "benchmarking/task_1/crystals_relaxed.extxyz",
        Path("data/lips-25-benchmarks/crystals_relaxed.extxyz"),
        "ab2deae59010fda60ef35dc7cca48ced07e58f38e79bff67906557f5f2f76a82",
        "benchmark",
    ),
    Artifact(
        "benchmarking/task_2/mq_errors.extxyz",
        Path("data/lips-25-benchmarks/mq_errors.extxyz"),
        "5cd7fb85c6d8e003706d648751f0036d2094878f02ce93f74b9d8e2ecb5aabf1",
        "benchmark",
    ),
    Artifact(
        "data/fine-tuning/lips-25-li7p3s11.extxyz",
        Path("data/lips-25-fine-tuning/lips-25-li7p3s11.extxyz"),
        "d7f6643f57b55ac0375bfbf2f8704f93b2a1c251a628aaa88b3a8f85d54f6e2c",
        "benchmark",
    ),
    Artifact(
        "data/fine-tuning/lips-25-li7p3s11-val.extxyz",
        Path("data/lips-25-fine-tuning/lips-25-li7p3s11-val.extxyz"),
        "b5753e6a0cb6b14609a6a16fd00a0c2fcb5555ca8bbe6e8f4d14ca74c6fbe26b",
        "benchmark",
    ),
    Artifact(
        "models/fine-tuned/maceomat0/model_1.pt",
        Path("artifacts/lips-25/mace-omat-finetuned-1.pt"),
        "63c673fcb7e30051e311f346325209391fe273420f30dcb81da237018fc07ac2",
        "benchmark",
    ),
    Artifact(
        "models/fine-tuned/maceomat0/model_2.pt",
        Path("artifacts/lips-25/mace-omat-finetuned-2.pt"),
        "e90d39ebb1e36852ff883865ab95aba8b9721372ef5cd6897c8af7b0cbc73aa9",
        "benchmark",
    ),
    Artifact(
        "models/fine-tuned/maceomat0/model_3.pt",
        Path("artifacts/lips-25/mace-omat-finetuned-3.pt"),
        "4f27a4806b1a31dcaf9c9001a3da22e09e02c1c8f9792f452e822fff10994dee",
        "benchmark",
    ),
    Artifact(
        "models/fine-tuned/maceomat0/model_4.pt",
        Path("artifacts/lips-25/mace-omat-finetuned-4.pt"),
        "9c23d06079a47d6268d4cdecebecc998871d429cd68c1ee226ec509ab8b16e26",
        "benchmark",
    ),
    Artifact(
        "models/fine-tuned/maceomat0/model_5.pt",
        Path("artifacts/lips-25/mace-omat-finetuned-5.pt"),
        "0b3dc5e5845c3f9ddcfdbbf07f2c8d1b259719f13f78a5ed0c8cc8adf9b24bfd",
        "benchmark",
    ),
    Artifact(
        "models/mace-models/cutoff/model_mace_cutoff_6_1.pt",
        Path("artifacts/lips-25/mace-lips25-cutoff6-repeat1.pt"),
        "580b14ff4b1b939ea26507d0403626c76616a725ddda810b117215914bd5b248",
        "benchmark",
    ),
    Artifact(
        "data/lips-25/train.extxyz",
        Path("data/lips-25/train.extxyz"),
        "63600195cfd760ae2103550f00181a84164c60362b6ea4b3c3f7633aa17ceb32",
        "full-dataset",
    ),
    Artifact(
        "data/lips-25/val.extxyz",
        Path("data/lips-25/val.extxyz"),
        "94e28b4cb50acb8305412ecec00e2ba341bfac58ed9574e6f5191b33a7b2431c",
        "full-dataset",
    ),
    Artifact(
        "data/lips-25/test.extxyz",
        Path("data/lips-25/test.extxyz"),
        "95f294f51ce9e71f6c35bb371a811447db2da623295813c4b29bcae39208ee0c",
        "full-dataset",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, received {actual}")


def fetch(artifact: Artifact, force: bool = False) -> str:
    destination = artifact.destination
    if destination.exists() and not force:
        verify(destination, artifact.sha256)
        return "verified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        print(f"downloading {artifact.source_path}", flush=True)
        with urllib.request.urlopen(artifact.url, timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        verify(temporary, artifact.sha256)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return "downloaded"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned LiPS-25 benchmark artifacts.")
    parser.add_argument(
        "--include-full-dataset",
        action="store_true",
        help="Also fetch the published train/validation/test splits used by the data audit.",
    )
    parser.add_argument("--force", action="store_true", help="Redownload existing files.")
    args = parser.parse_args()
    selected = [
        artifact
        for artifact in ARTIFACTS
        if artifact.group == "benchmark" or args.include_full_dataset
    ]
    for artifact in selected:
        status = fetch(artifact, force=args.force)
        print(f"{status}: {artifact.destination}")
    print(f"LiPS-25 inputs pinned to upstream commit {UPSTREAM_COMMIT}")


if __name__ == "__main__":
    main()
