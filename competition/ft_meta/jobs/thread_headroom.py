"""Prints how many of N threads this container could start at once (N when nothing stops it), then ends them all.
usage: thread_headroom.py N"""

import sys
import threading

threading.stack_size(64 * 1024)
release, threads = threading.Event(), []
try:
    while len(threads) < int(sys.argv[1]):
        threads.append(threading.Thread(target=release.wait))
        threads[-1].start()
except RuntimeError:
    pass
release.set()
for thread in threads:
    thread.join()
print(len(threads))
