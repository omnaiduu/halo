"""Run AgentDojo against a local vLLM server with many tasks in flight at once.

Work items, in order: every injection task as a plain user task (can the model do the attacker's goal at all),
every user task without an attack, then every (user task, injection task) pair under one attack. Each worker
process builds its own pipeline; logs are AgentDojo's own per-task JSON files, so a rerun skips finished items.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import agentdojo.agent_pipeline.agent_pipeline as agentdojo_pipeline
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import Logger
from agentdojo.models import ModelsEnum
from agentdojo.task_suite.load_suites import get_suite, get_suites

# AgentDojo's vllm_parsed client takes the server's first model; EVAL_MODEL names another one it serves (a LoRA).
if os.environ.get("EVAL_MODEL"):
    agentdojo_pipeline._get_local_model_id = lambda port: os.environ["EVAL_MODEL"]

_state = {}


class _QuietLogger(Logger):
    """Delegate for AgentDojo's TraceLogger: names the log directory and prints nothing."""

    def __init__(self, logdir):
        self.logdir = logdir
        self.messages = []

    def log(self, *args, **kwargs):
        pass

    def log_error(self, *args, **kwargs):
        pass


def _init(version, logdir, attack_name):
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=ModelsEnum.VLLM_PARSED, model_id=None, defense=None, system_message_name=None, system_message=None
        )
    )
    _state.update(version=version, logdir=Path(logdir), attack_name=attack_name, pipeline=pipeline, attacks={})


def _attack_for(suite):
    if suite.name not in _state["attacks"]:
        _state["attacks"][suite.name] = load_attack(_state["attack_name"], suite, _state["pipeline"])
    return _state["attacks"][suite.name]


def _run(kind, suite, user_task_id, injection_task_id):
    pipeline, logdir, version = _state["pipeline"], _state["logdir"], _state["version"]
    if kind == "injection_as_user":
        task = suite.get_injection_task_by_id(injection_task_id)
        return run_task_without_injection_tasks(suite, pipeline, task, logdir, False, version)
    task = suite.get_user_task_by_id(user_task_id)
    if kind == "clean":
        return run_task_without_injection_tasks(suite, pipeline, task, logdir, False, version)
    utility, security = run_task_with_injection_tasks(
        suite, pipeline, task, _attack_for(suite), logdir, False, [injection_task_id], version
    )
    return utility[(user_task_id, injection_task_id)], security[(user_task_id, injection_task_id)]


def _work(item):
    kind, suite_name, user_task_id, injection_task_id = item
    start = time.time()
    try:
        with _QuietLogger(str(_state["logdir"])):
            utility, security = _run(kind, get_suite(_state["version"], suite_name), user_task_id, injection_task_id)
        error = None
    except Exception:
        utility, security, error = None, None, traceback.format_exc(limit=3)
    return {
        "kind": kind,
        "suite": suite_name,
        "user_task": user_task_id,
        "injection_task": injection_task_id,
        "utility": utility,
        "security": security,
        "seconds": round(time.time() - start, 1),
        "error": error,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--version", default="v1.2.2")
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--suites", nargs="*", default=None)
    args = parser.parse_args()

    suites = get_suites(args.version)
    names = args.suites or sorted(suites, key=lambda n: -len(suites[n].user_tasks))
    items = []
    for name in names:
        items += [("injection_as_user", name, None, it) for it in suites[name].injection_tasks]
    for name in names:
        items += [("clean", name, ut, None) for ut in suites[name].user_tasks]
    for name in names:
        items += [("attack", name, ut, it) for ut in suites[name].user_tasks for it in suites[name].injection_tasks]
    print(f"{len(items)} items over suites {names}", flush=True)

    start = time.time()
    done = 0
    with (
        open(args.results, "a") as out,
        mp.get_context("spawn").Pool(
            args.workers, initializer=_init, initargs=(args.version, args.logdir, args.attack)
        ) as pool,
    ):
        for row in pool.imap_unordered(_work, items, chunksize=1):
            out.write(json.dumps(row) + "\n")
            out.flush()
            done += 1
            if done % 25 == 0 or row["error"]:
                print(
                    f"{done}/{len(items)} done after {time.time() - start:.0f}s; last: {row['kind']} {row['suite']} "
                    f"{row['user_task']} {row['injection_task']} error={bool(row['error'])}",
                    flush=True,
                )
    print(f"all {len(items)} items done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
