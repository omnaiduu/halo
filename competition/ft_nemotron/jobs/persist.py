"""Shell steps that move a job's outputs into its mounted bucket and hold the job until a watcher outside has
checked them: watch.py for a directory (persist), watch_archive.py for one archive (persist_archive)."""


def persist(local, remote, wait_minutes=20):
    return (
        f"mkdir -p {remote} && cp -r {local}/. {remote}/; sync; "
        f"(cd {local} && find . -type f -printf '%P %s\\n') > /tmp/manifest.txt; "
        f"cp /tmp/manifest.txt {remote}/manifest.txt; sync; "
        f"for i in $(seq 1 {wait_minutes * 6}); do [ -f {remote}/.verified ] && echo VERIFIED && break; sleep 10; done"
    )


def persist_archive(local, remote, wait_minutes=15):
    """Pack <local> into one archive and copy it alone into the mounted bucket, so it travels in the mount's first
    upload batch; print its size and sha256 for watch_archive.py and hold the job until its .verified marker. Without
    the marker, print the test, calibration and general-skills replies base64-encoded into the job log instead."""
    core = "$(find . -name 'test_*.jsonl' -o -name 'calib_*.jsonl' -o -name 'general.jsonl')"
    return (
        f"mkdir -p /tmp/pack && tar czf /tmp/pack/results.tgz -C {local} . && "
        f"echo PACKED $(stat -c %s /tmp/pack/results.tgz) $(sha256sum /tmp/pack/results.tgz | cut -d' ' -f1); "
        f"mkdir -p {remote} && cp /tmp/pack/results.tgz {remote}/results.tgz; sync; "
        f"for i in $(seq 1 {wait_minutes * 6}); do [ -f {remote}/.verified ] && echo VERIFIED && break; sleep 10; done; "
        f"[ -f {remote}/.verified ] || (cd {local} && tar czf /tmp/pack/core.tgz {core} && "
        f"echo CORE $(sha256sum /tmp/pack/core.tgz | cut -d' ' -f1) && echo B64BEGIN && "
        f"base64 -w 2000 /tmp/pack/core.tgz && echo B64END)"
    )
