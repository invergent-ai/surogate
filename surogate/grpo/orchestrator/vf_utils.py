import asyncio
import contextlib
import logging
import multiprocessing as mp
import queue as _queue_mod
from collections.abc import Awaitable, Callable
from itertools import cycle
from logging.handlers import QueueHandler
from threading import Event, Thread
from typing import Any, cast

import verifiers as vf
from verifiers.serve import EnvClient, ZMQEnvClient, ZMQEnvServer
from verifiers.utils.serve_utils import get_free_port

from surogate.grpo.utils.logger import InterceptHandler, ProgressTracker, get_logger

DEFAULT_RETRIES = 0
REQUIRED_STATE_COLUMNS = ["trajectory", "sampling_args"]
DEFAULT_STATE_COLUMNS = []


def _install_subprocess_log_forwarding(log_queue: "mp.Queue", log_prefix: str) -> None:
    """Forward env-subprocess log records to the parent's listener.

    Strategy: attach a single QueueHandler to the root logger. Records from the
    env's own modules already propagate to root. The verifiers logger has
    `propagate=False` after `setup_logging` runs, so we monkey-patch that
    function to flip propagation back on after it configures its own handlers.
    Filtering thresholds set by `setup_logging` (console/file levels) still
    apply per-logger; we just relay whatever passes them.
    """
    import logging
    import verifiers.utils.logging_utils as _vf_log_mod

    class _PrefixFilter(logging.Filter):
        def __init__(self, prefix: str):
            super().__init__()
            self._prefix = prefix

        def filter(self, record: logging.LogRecord) -> bool:
            record.surogate_env_prefix = self._prefix
            return True

    qh = QueueHandler(log_queue)
    qh.setLevel(logging.DEBUG)
    qh.addFilter(_PrefixFilter(log_prefix))

    root = logging.getLogger()
    root.addHandler(qh)
    root.setLevel(logging.DEBUG)

    # Silence per-request HTTP chatter from httpx/httpcore/openai. With one
    # rollout making many chat-completion calls, INFO-level "HTTP Request: POST
    # ... 200 OK" lines drown out actual env logs in the parent's stream.
    for _noisy in ("httpx", "httpcore", "openai._base_client"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    _orig_setup = _vf_log_mod.setup_logging

    def _patched_setup_logging(*args, **kwargs):
        _orig_setup(*args, **kwargs)
        # setup_logging sets verifiers.propagate=False; override so its records
        # reach our root QueueHandler. Per-logger thresholds it set are kept.
        logging.getLogger("verifiers").propagate = True

    _vf_log_mod.setup_logging = _patched_setup_logging
    # ZMQEnvServer imports vf.setup_logging under that exact name; rebind.
    import verifiers as _vf

    _vf.setup_logging = _patched_setup_logging


def _run_env_server_with_path(
    env_path: str | None,
    log_queue: "mp.Queue | None",
    log_prefix: str | None,
    *args,
    **kwargs,
):
    from surogate.grpo.tool_client import install_tool_token_client

    install_tool_token_client()
    if env_path:
        import sys

        sys.path.insert(0, env_path)
    if log_queue is not None and log_prefix is not None:
        _install_subprocess_log_forwarding(log_queue, log_prefix)
    ZMQEnvServer.run_server(*args, **kwargs)


def start_env_log_listener(log_queue: "mp.Queue") -> tuple[Thread, Event]:
    """Drain log records from `log_queue` and emit them via the surogate logger.

    Each record carries a `surogate_env_prefix` attribute (set by the env
    subprocess's filter) which is rendered as a "[<env>]" prefix on the
    forwarded message. Returns (thread, stop_event); call `stop_event.set()` and
    put a `None` on the queue to terminate the listener cleanly.
    """
    from surogate.grpo.utils.logger import get_logger

    parent_logger = get_logger()
    stop_event = Event()

    _LEVEL_NAMES = {
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        logging.WARNING: "WARNING",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "ERROR",  # surogate disables critical; map to error
    }

    def _drain():
        while not stop_event.is_set():
            try:
                record = log_queue.get(timeout=0.5)
            except _queue_mod.Empty:
                continue
            except (EOFError, OSError):
                # Producer side died (e.g. SIGKILL on env subprocess); queue is
                # broken. Nothing more to drain.
                return
            if record is None:
                break
            try:
                prefix = getattr(record, "surogate_env_prefix", None)
                # QueueHandler.prepare() in the child has already inlined
                # exc_info into the formatted message and nulled record.args
                # and exc_text. record.getMessage() returns the formatted text.
                msg = record.getMessage()
                if prefix:
                    msg = f"[{prefix}] {msg}"
                level = _LEVEL_NAMES.get(record.levelno, "INFO")
                parent_logger.log(level, msg)
            except Exception:
                # Never let a log forwarding failure kill the listener.
                pass

    thread = Thread(target=_drain, daemon=True, name="env-log-listener")
    thread.start()
    return thread, stop_event


def spawn_env_server(
    env_id: str,
    env_args: dict[str, Any],
    extra_env_kwargs: dict[str, Any],
    address: str | None = None,
    env_path: str | None = None,
    log_queue: "mp.Queue | None" = None,
    log_prefix: str | None = None,
    # logging configs
    log_level: str | None = None,
    log_dir: str | None = None,
    json_logging: bool = False,
) -> tuple[str, mp.Process]:
    """
    Starts a ZMQEnvServer process in a subprocess.

    Mirrors vf.Environment.start_server(). The server writes its own file logs
    under `log_dir` (env_server.log plus one env_worker_N.log per worker);
    console output is disabled since records are forwarded to the parent via
    `log_queue` instead.
    """
    address = address or f"tcp://127.0.0.1:{get_free_port()}"
    # Use spawn to avoid inheriting file descriptors (e.g. sockets) from
    # the parent process, which has caused hangs when multiple env server
    # subprocesses share the same fds.
    process = mp.get_context("spawn").Process(
        target=_run_env_server_with_path,
        args=(
            env_path,
            log_queue,
            log_prefix,
            env_id,
            env_args,
            extra_env_kwargs,
        ),
        kwargs=dict(
            address=address,
            log_level=log_level,
            log_dir=log_dir,
            console_logging=False,
            json_logging=json_logging,
        ),
        daemon=False,  # cannot run daemon because env server uses subprocesses
    )
    process.start()

    return address, process


def setup_env_client(
    address: str,
    name: str | None = None,
    # health check configs
    health_check_interval: float = 1.0,  # 1s
    startup_timeout: float = 600.0,  # 10m
    recovery_timeout: float = 600.0,  # 10m
) -> EnvClient:
    """Sets up a ZMQEnvClient for a given address."""
    return ZMQEnvClient(
        address=address,
        name=name,
        health_check_interval=health_check_interval,
        startup_timeout=startup_timeout,
        recovery_timeout=recovery_timeout,
    )


async def wait_for_env_servers(env_clients: list[EnvClient]) -> None:
    await asyncio.gather(*[env_client.wait_for_server_startup() for env_client in env_clients])


async def run_rollout(
    env: vf.Environment,
    client: vf.ClientConfig,
    model_name: str,
    example: dict,
    sampling_args: dict,
    max_retries: int = DEFAULT_RETRIES,
    state_columns: list[str] = DEFAULT_STATE_COLUMNS,
) -> vf.RolloutOutput:
    """
    Wrapper for vf.Environment.run_rollout().

    Asynchronously generates and scores one rollout.
    """
    state_columns = state_columns + REQUIRED_STATE_COLUMNS
    rollout_input = vf.RolloutInput(**example)
    return await env.run_rollout(
        rollout_input,
        client=client,
        model=model_name,
        sampling_args=sampling_args,
        max_retries=max_retries,
        state_columns=state_columns,
    )


async def run_group(
    env: vf.Environment,
    client: vf.ClientConfig,
    model_name: str,
    example: dict,
    rollouts_per_example: int,
    sampling_args: dict,
    max_retries: int = DEFAULT_RETRIES,
    state_columns: list[str] = DEFAULT_STATE_COLUMNS,
) -> list[vf.RolloutOutput]:
    """
    Wrapper for vf.Environment.run_group().

    Asynchronously generates and scores a group.
    """
    state_columns = state_columns + REQUIRED_STATE_COLUMNS
    group_inputs = [vf.RolloutInput(**example) for _ in range(rollouts_per_example)]
    return await env.run_group(
        group_inputs,
        client=client,
        model=model_name,
        sampling_args=sampling_args,
        max_retries=max_retries,
        state_columns=state_columns,
    )


# TODO: migrate this to vf.Environment.generate() once it supports multiple clients
async def generate(
    env: vf.Environment,
    model_name: str,
    examples: list,
    rollouts_per_example: int,
    sampling_args: dict,
    clients: list[vf.ClientConfig] | None = None,
    get_client: Callable[[], Awaitable[vf.ClientConfig]] | None = None,
    max_retries: int = DEFAULT_RETRIES,
    state_columns: list[str] = DEFAULT_STATE_COLUMNS,
    pbar_description: str = "Generating rollouts",
    deferred_tasks: set[str] | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> list[vf.RolloutOutput]:
    """
    Wrapper for vf.Environment.generate().

    NOTE: Currently we cannot use vf.Environment.generate() directly because it does not support multiple clients.

    Asynchronously generates and scores a list of groups.

    *deferred_tasks* names the tasks whose rubric scores a whole group, which run
    with ``score_rollouts=False``. Their groups are scored here, as each completes;
    without it every rollout comes back carrying its default reward.
    """

    if not clients and get_client is None:
        raise ValueError("generate requires at least one client or a get_client callback")

    if get_client is None:
        client_cycle = cycle(clients)

        async def get_client() -> vf.ClientConfig:
            return next(client_cycle)

    total_rollouts = len(examples) * rollouts_per_example
    pbar = ProgressTracker(total=total_rollouts, desc=pbar_description)

    async def run_group_with_progress(example):
        # Held only while the group generates: scoring does not call the server.
        async with semaphore or contextlib.nullcontext():
            result = await _run_group(example)
        scored = await score_group_best_effort(env, result, deferred_tasks or set())
        pbar.update(rollouts_per_example)
        return scored

    async def _run_group(example):
        client = await get_client()
        return await run_group(
            env=env,
            client=client,
            model_name=model_name,
            example=example,
            rollouts_per_example=rollouts_per_example,
            max_retries=max_retries,
            state_columns=state_columns,
            sampling_args=sampling_args,
        )
        # Scored by the caller, where the group still is one, and concurrently with
        # the other groups' generation rather than after all of them. A group that
        # could not be scored comes back empty and drops out of the flatten below.

    try:
        group_outputs_list: list[list[vf.RolloutOutput]] = await asyncio.gather(
            *[run_group_with_progress(example) for example in examples]
        )
    finally:
        pbar.close()

    return [output for group_outputs in group_outputs_list for output in group_outputs]


async def evaluate(
    env: vf.Environment,
    model_name: str,
    sampling_args: dict,
    num_examples: int,
    rollouts_per_example: int,
    clients: list[vf.ClientConfig] | None = None,
    get_client: Callable[[], Awaitable[vf.ClientConfig]] | None = None,
    max_retries: int = DEFAULT_RETRIES,
    state_columns: list[str] = DEFAULT_STATE_COLUMNS,
    semaphore: asyncio.Semaphore | None = None,
) -> list[vf.RolloutOutput]:
    """
    Wrapper for vf.Environment.evaluate().

    NOTE: Currently we cannot use vf.Environment.evaluate() directly because it does not support multiple clients.
          Instead, we use our generate() wrapper which round-robins clients.

    """
    inputs = env._get_eval_inputs(num_examples, rollouts_per_example)
    outputs = await generate(
        env=env,
        clients=clients,
        get_client=get_client,
        model_name=model_name,
        examples=inputs,
        # _get_eval_inputs() already repeats the examples, this currently means
        # we do not support eval envs with group scoring well -- this should be
        # resolved once we can use vf.Environment.generate() and
        # vf.Environment.evaluate() directly though
        rollouts_per_example=1,
        sampling_args=sampling_args,
        max_retries=max_retries,
        state_columns=state_columns,
        semaphore=semaphore,
    )
    return outputs


# TODO: remove once usage is tracked by verifiers
def get_prompt_len(output: vf.RolloutOutput) -> int:
    """
    Computes the number of prompt tokens from vf.RolloutOutput. Defined as the
    number of prompt ids from the first trajectory step. If raw tokens are not
    available, falls back to checking the usage of the first response.
    """
    if not output["trajectory"]:
        return 0
    first_step = output["trajectory"][0]
    if first_step["tokens"] is not None:
        return len(first_step["tokens"]["prompt_ids"])
    first_step_response = first_step["response"]
    return (first_step_response.get("usage") or {}).get("prompt_tokens", 0)


# TODO: remove once usage is tracked by verifiers
def get_seq_len(output: vf.RolloutOutput) -> int:
    """
    Computes the number of tokens from vf.RolloutOutput. Defined as the sum of prompt
    and completion tokens from the last trajectory step. If raw tokens are not
    available, falls back to checking the usage of the last response.
    """
    if not output["trajectory"]:
        return 0
    last_step = output["trajectory"][-1]
    if last_step["tokens"] is not None:
        return len(last_step["tokens"]["prompt_ids"]) + len(last_step["tokens"]["completion_ids"])
    last_step_response = last_step["response"]
    return (last_step_response.get("usage") or {}).get("total_tokens", 0)


# TODO: remove once usage is tracked by verifiers
def get_completion_len(output: vf.RolloutOutput) -> int:
    """
    Computes the number of completion tokens from vf.RolloutOutput. Defined as
    the difference between the total number of tokens and the number of prompt
    tokens.
    """
    return get_seq_len(output) - get_prompt_len(output)


def get_task(example_or_rollout: dict) -> str | None:
    """Return the environment name a dataset example or RolloutOutput belongs to.

    verifiers >= 0.2 dropped the top-level `task` column; EnvGroup routes via
    `info["env_id"]` instead (a string, or a list for nested groups — the head
    names the top-level sub-environment). Falls back to the legacy `task` key so
    pre-upgrade WAL/checkpoint entries still resolve.
    """
    info = example_or_rollout.get("info")
    if isinstance(info, dict):
        route = info.get("env_id")
        if isinstance(route, str):
            return route
        if isinstance(route, (list, tuple)) and route:
            return str(route[0])
    task = example_or_rollout.get("task")
    return task if isinstance(task, str) else None


def _span_ms(timing: dict | None, span_name: str) -> float:
    """Extract a phase duration in milliseconds from a serialized RolloutTiming.

    verifiers >= 0.2 replaced the flat `{generation_ms, scoring_ms, total_ms}`
    timing dict with nested TimeSpans (seconds). Handles both shapes.
    """
    if not isinstance(timing, dict):
        return 0.0
    legacy = timing.get(f"{span_name}_ms")
    if isinstance(legacy, (int, float)):
        return float(legacy)
    span = timing.get(span_name)
    if isinstance(span, dict):
        duration = span.get("duration")
        if not isinstance(duration, (int, float)):
            duration = max(float(span.get("end", 0.0)) - float(span.get("start", 0.0)), 0.0)
        return float(duration) * 1000.0
    return 0.0


def get_generation_ms(output: vf.RolloutOutput) -> float:
    return _span_ms(output.get("timing"), "generation")


def get_scoring_ms(output: vf.RolloutOutput) -> float:
    return _span_ms(output.get("timing"), "scoring")


def task_uses_group_scoring(env: vf.Environment, task_name: str) -> bool:
    """Check if a task's rubric contains any group-level reward functions."""
    rubric = env.get_env_for_name(task_name).rubric
    return any(rubric._is_group_func(func) for func in rubric._get_reward_funcs())


def group_scoring_failed(group: list[vf.RolloutOutput]) -> bool:
    """Whether a scored group is carrying a judge failure rather than a score.

    A judge-backed rubric does not necessarily raise when its judge fails.
    RULER's `swallow_exceptions` defaults to true, in which case it flags
    `ruler_judge_failed` on every state and returns a reward of 0.0 for the whole
    group. Returning normally with zeros is indistinguishable, downstream, from a
    group the model genuinely scored zero on: exactly the confident zero this
    whole path exists to stop reporting.
    """
    return any(
        key.endswith("_judge_failed") and float(value) > 0.0
        for rollout in group
        for key, value in (rollout.get("metrics") or {}).items()
    )


async def score_group_best_effort(
    env: vf.Environment,
    group: list[vf.RolloutOutput],
    deferred_tasks: set[str],
) -> list[vf.RolloutOutput]:
    """``score_group_if_deferred``, but an unscorable group is dropped, not reported.

    Returns the group, or empty if it could not be scored. A caller aggregating
    these wants nothing rather than zeros: a val mean dragged to zero by a failed
    judge is indistinguishable from a model that has stopped learning, which is
    the reading this metric invites and the reason this path exists.

    Covers both shapes of failure, because a rubric can express it either way: a
    raise (`swallow_exceptions: false`) and a returned zero with the failure
    flagged in the metrics (the default).
    """
    if not deferred_tasks:
        return group
    try:
        await score_group_if_deferred(env, group, deferred_tasks)
        # Inside the `try`, not after it: this reads metric values written by every
        # rubric in the group and coerces them, and a non-numeric one raising here
        # would propagate through a `gather` with no `return_exceptions` and kill the
        # run -- the exact failure this function exists to absorb.
        failed = group_scoring_failed(group)
    except Exception as e:
        get_logger().warning(f"Scoring a validation group failed, dropping it: {e}")
        return []
    if failed:
        get_logger().warning("A validation group's judge failed; dropping it rather than reporting 0.0.")
        return []
    return group


async def score_group_if_deferred(
    env: vf.Environment,
    group: list[vf.RolloutOutput],
    deferred_tasks: set[str],
) -> None:
    """Score one already-formed group whose env defers scoring, in place.

    A group-level rubric ranks trajectories against each other, so rollouts for
    these tasks are generated with ``score_rollouts=False`` and the group is
    scored once complete. Any caller that generates and does not do this gets
    rollouts still carrying their default reward, and every statistic over them
    reads as a confident zero.

    Takes a group rather than a batch on purpose: a batch has to be re-grouped,
    and ``example_id`` is not unique within one, because the val buffer samples
    with replacement. Two draws of the same example would merge into a single
    judged group of the wrong size.
    """
    if not group or not deferred_tasks:
        return
    task = get_task(group[0])
    if task not in deferred_tasks:
        return
    await env.get_env_for_name(task).rubric.score_group(cast(list[vf.State], group))


def intercept_vf_logging(logger: str = "verifiers", level: str = "DEBUG", prefix: str | None = None):
    """Intercepts verifiers logging and routes through prime-rl logger with optional prefix."""
    vf_logger = logging.getLogger(logger)
    vf_logger.handlers.clear()
    vf_logger.addHandler(InterceptHandler(prefix=prefix))
    vf_logger.setLevel(level.upper())
    vf_logger.propagate = False
