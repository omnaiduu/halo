"""Builds the browsing environment as the pre-test does and opens one site page, failing loud if the browser cannot."""

import json
import sys

from halo.environments.registry import build_environment

env = build_environment("browsing", json.loads(sys.argv[1]))
try:
    env.verify_backend()
    print("browsing environment verified")
finally:
    env.close()
