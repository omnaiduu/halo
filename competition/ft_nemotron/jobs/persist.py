"""Shell steps that move a job's outputs into its mounted bucket and hold the job until a watcher outside has
checked them: watch.py for a directory (persist), watch_archive.py for one archive (persist_archive), watch_save.py for a
checkpoint written one file per mount (save_through_mounts and its wait)."""

SAVE_THRESHOLD = "+100M"  # find -size test for a file that gets a mount of its own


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


def save_through_mounts(src, name, mounts, extra):
    """Start copying checkpoint <src> (a shell expression) into mounts /m0../m<mounts-1>, under <name>/, in the
    background: each file over 100 MiB through a mount of its own, the rest and <extra> packed as small.tgz through the
    last mount. Logs "SAVING <path> <bytes>" as each copy finishes; save_wait() waits for them."""
    big = mounts - 1
    return (
        f"n=0; for f in $(cd {src} && find . -type f -size {SAVE_THRESHOLD} -printf '%P\\n' | sort); do "
        f'if [ $n -ge {big} ]; then echo "SAVE FAILED: more than {big} large files"; break; fi; '
        f"mkdir -p /m$n/{name}/$(dirname $f) && (cp {src}/$f /m$n/{name}/$f && echo SAVING $f $(stat -c %s {src}/$f)) & "
        f"n=$((n+1)); done; "
        f"(cd {src} && find . -type f ! -size {SAVE_THRESHOLD} -printf '%P\\n' > /tmp/small.txt && "
        f"tar czf /tmp/small.tgz -T /tmp/small.txt {extra} && mkdir -p /m{big}/{name} && "
        f"cp /tmp/small.tgz /m{big}/{name}/small.tgz && echo SAVING small.tgz $(stat -c %s /tmp/small.tgz)) & "
    )


def save_wait(name, mounts, wait_minutes):
    """Wait for save_through_mounts' copies, then hold the job until watch_save.py drops .verified."""
    marker = f"/m{mounts - 1}/{name}/.verified"
    return (
        f"wait; sync; echo SAVES LISTED; "
        f"for i in $(seq 1 {wait_minutes * 6}); do [ -f {marker} ] && echo SAVE VERIFIED && break; sleep 10; done; "
        f"[ -f {marker} ] || echo SAVE NOT VERIFIED"
    )
