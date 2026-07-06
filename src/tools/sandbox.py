"""Docker sandbox: run the test bed's pytest suite in an isolated container.

Uses the Docker SDK to spin up a short-lived container from the pre-built
``repo-agent-sandbox`` image, bind-mount the test bed at ``/app``, run pytest,
and return stdout/stderr + exit code. The container is always removed after the
run (even on error), so repeated calls never leak containers.
"""
from __future__ import annotations

import os
from typing import Optional

import docker
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from requests.exceptions import ReadTimeout

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RepoAgentSandboxError(Exception):
    """Raised for sandbox setup/execution failures (e.g. Docker not running)."""


def run_tests_in_sandbox(
    test_bed_dir: Optional[str] = None,
    image: Optional[str] = None,
    timeout_s: Optional[int] = None,
) -> dict:
    """Run pytest against ``test_bed_dir`` inside a Docker container.

    Returns a dict::

        {"exit_code": int, "stdout": str, "stderr": str, "timed_out": bool}

    Raises ``RepoAgentSandboxError`` if Docker itself is unavailable or the
    sandbox image is missing (with a friendly, actionable message).
    """
    test_bed_dir = os.path.abspath(test_bed_dir or settings.test_bed_dir)
    image = image or settings.sandbox_docker_image
    timeout_s = timeout_s or settings.sandbox_timeout_s

    try:
        client = docker.from_env()
        # Fail fast with a clear message if the daemon isn't reachable.
        client.ping()
    except DockerException as exc:
        raise RepoAgentSandboxError(
            "Could not connect to the Docker daemon. Is Docker Desktop running? "
            f"(underlying error: {exc})"
        ) from exc

    container = None
    timed_out = False
    try:
        try:
            container = client.containers.run(
                image=image,
                command=["pytest", "-q", "--tb=short"],
                volumes={test_bed_dir: {"bind": "/app", "mode": "rw"}},
                working_dir="/app",
                detach=True,
                network_mode="none",  # no network needed; keeps the sandbox isolated
                mem_limit=settings.sandbox_mem_limit,
            )
        except ImageNotFound as exc:
            raise RepoAgentSandboxError(
                f"Sandbox image '{image}' not found. Build it first:\n"
                "  docker build -t repo-agent-sandbox -f sandbox.Dockerfile ."
            ) from exc

        # Wait for completion, bounded by timeout.
        try:
            result = container.wait(timeout=timeout_s)
            exit_code = int(result.get("StatusCode", 1))
        except (ReadTimeout, NotFound) as exc:
            logger.warning("Sandbox test run timed out after %ss: %s", timeout_s, exc)
            timed_out = True
            exit_code = 124  # conventional timeout exit code
            try:
                container.kill()
            except (APIError, NotFound):
                pass

        # Fetch stdout and stderr separately for cleaner reporting.
        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")

        return {
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": timed_out,
        }
    finally:
        # Guarantee cleanup on every path, including exceptions.
        if container is not None:
            try:
                container.remove(force=True)
            except (APIError, NotFound):
                pass
