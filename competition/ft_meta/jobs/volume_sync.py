"""Copies files between the Modal volume ftmeta-eval and /bucket, for an eval that runs outside Modal.

Usage: python volume_sync.py get <volume path>...   (a file or a folder, mirrored to /bucket/<path>)
       python volume_sync.py put <local folder under /bucket> [folder name to skip]...
Needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in the environment.
"""

import pathlib
import sys

import modal

ROOT = pathlib.Path("/bucket")
volume = modal.Volume.from_name("ftmeta-eval")


def get(paths: list[str]) -> None:
    for path in paths:
        entries = [entry for entry in volume.listdir(path, recursive=True) if entry.type == modal.volume.FileEntryType.FILE]
        if not entries:
            raise SystemExit(f"nothing on the volume at {path}")
        for entry in entries:
            local = ROOT / entry.path
            local.parent.mkdir(parents=True, exist_ok=True)
            with open(local, "wb") as handle:
                volume.read_file_into_fileobj(entry.path, handle)
            print("got", entry.path, local.stat().st_size, flush=True)


def put(folder: str, skip: list[str]) -> None:
    """Uploads every file under ``folder`` except those inside a folder named in ``skip``: AgentDojo's per-task
    logs run to thousands of files, and re-sending them every few minutes outlasted the copy interval."""
    local = pathlib.Path(folder).resolve()
    with volume.batch_upload(force=True) as batch:
        for path in sorted(local.rglob("*")):
            if path.is_file() and not set(skip) & set(path.relative_to(local).parts[:-1]):
                batch.put_file(str(path), "/" + str(path.relative_to(ROOT)))
    print("put", local, flush=True)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    {"get": get, "put": lambda args: put(args[0], args[1:])}[action](args)
