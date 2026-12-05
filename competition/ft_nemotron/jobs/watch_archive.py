"""Fetch a job's results archive (persist_archive) and check it against the size and sha256 the job logged; then drop
the .verified marker so the job may exit, and unpack it. If the job ends without that, rebuild the core archive from
the base64 in its log. Usage: watch_archive.py <job id> <bucket> <prefix> <dest dir> [timeout minutes]"""

import base64
import hashlib
import subprocess
import sys
import tempfile
import time

from hub import HF_CLI
from huggingface_hub import HfApi

job_id, bucket, prefix, dest = sys.argv[1:5]
deadline = time.time() + 60 * (int(sys.argv[5]) if len(sys.argv) > 5 else 240)
api = HfApi()


def log_lines():
    return list(api.fetch_job_logs(job_id=job_id))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unpack(path):
    subprocess.run(["mkdir", "-p", dest], check=True)
    subprocess.run(["tar", "xzf", path, "-C", dest], check=True)
    print(f"unpacked into {dest}", flush=True)


def from_log(lines):
    want = next((line.split()[1] for line in lines if line.startswith("CORE ")), None)
    start = next((i for i, line in enumerate(lines) if line.strip() == "B64BEGIN"), None)
    end = next((i for i, line in enumerate(lines) if line.strip() == "B64END"), None)
    if want is None or start is None or end is None:
        return False
    data = base64.b64decode("".join(line.strip() for line in lines[start + 1 : end]))
    if hashlib.sha256(data).hexdigest() != want:
        print("core archive in the log is damaged", flush=True)
        return False
    with tempfile.NamedTemporaryFile(suffix=".tgz") as f:
        f.write(data)
        f.flush()
        unpack(f.name)
    print("RECOVERED core replies from the log", flush=True)
    return True


while time.time() < deadline:
    status = api.inspect_job(job_id=job_id).status.stage
    lines = log_lines()
    packed = next((line.split()[1:3] for line in lines if line.startswith("PACKED ")), None)
    if packed is None:
        print(f"{time.strftime('%H:%M:%S')} job {status}, not packed yet", flush=True)
        if status in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            sys.exit(f"job ended ({status}) without packing")
    else:
        size, want = int(packed[0]), packed[1]
        listing = subprocess.run(
            [HF_CLI, "buckets", "list", f"{bucket}/{prefix}", "-R"], capture_output=True, text=True
        ).stdout
        have = {
            line.split()[-1]: int(line.split()[0])
            for line in listing.splitlines()
            if line.split() and line.split()[0].isdigit()
        }
        if have.get(f"{prefix}/results.tgz") == size:
            with tempfile.TemporaryDirectory() as d:
                subprocess.run(
                    [HF_CLI, "buckets", "cp", f"hf://buckets/{bucket}/{prefix}/results.tgz", f"{d}/r.tgz"],
                    check=True,
                    capture_output=True,
                )
                if sha256(f"{d}/r.tgz") == want:
                    with open(f"{d}/ok", "w") as f:
                        f.write("ok\n")
                    subprocess.run(
                        [HF_CLI, "buckets", "cp", f"{d}/ok", f"hf://buckets/{bucket}/{prefix}/.verified"],
                        check=True,
                        capture_output=True,
                    )
                    print(f"VERIFIED {size / 1e6:.1f} MB", flush=True)
                    unpack(f"{d}/r.tgz")
                    sys.exit(0)
                print("archive in the bucket does not match the logged sha256 yet", flush=True)
        else:
            print(
                f"{time.strftime('%H:%M:%S')} job {status}, archive {size / 1e6:.1f} MB not in the bucket yet",
                flush=True,
            )
        if status in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            sys.exit(0 if from_log(lines) else f"job ended ({status}); archive never arrived")
    time.sleep(30)
sys.exit("timed out")
