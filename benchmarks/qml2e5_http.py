"""Measure validated output over the same loopback HTTP transport for both arms."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Set
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import perf_counter
from typing import TypedDict


class Attempt(TypedDict):
    attempt: int
    text: str
    valid: bool
    elapsed_ms: float


class Measurement(TypedDict):
    ttft_ms: float | None
    text: str
    attempts: list[Attempt]
    elapsed_ms: float
    valid: bool


@dataclass
class _Request:
    arm: str
    produce: Callable[[int], Iterator[str]]
    allowed: frozenset[str]
    attempts: list[Attempt] = field(default_factory=list)
    error: Exception | None = None


class _ComparisonServer(HTTPServer):
    request_job: _Request | None = None


class _ComparisonHandler(BaseHTTPRequestHandler):
    server: _ComparisonServer
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        job = self.server.request_job
        if self.path != "/" or job is None:
            self._start_response(404)
            return

        try:
            self._generate(job)
        except Exception as error:
            job.error = error

    def _start_response(self, status: int) -> None:
        self.send_response_only(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()

    def _generate(self, job: _Request) -> None:
        stream = job.arm == "gpu"
        if stream:
            self._start_response(200)

        for attempt in range(1 if stream else 3):
            start = perf_counter()
            chunks = []
            for chunk in job.produce(attempt):
                if chunk:
                    chunks.append(chunk)
                    if stream:
                        self.wfile.write(chunk.encode("utf-8"))
            text = "".join(chunks)
            valid = text in job.allowed
            job.attempts.append(
                {
                    "attempt": attempt,
                    "text": text,
                    "valid": valid,
                    "elapsed_ms": (perf_counter() - start) * 1000,
                }
            )
            if valid:
                if not stream:
                    self._start_response(200)
                    self.wfile.write(text.encode("utf-8"))
                return

        if not stream:
            self._start_response(422)


def _request_output(port: int) -> tuple[int, str, float | None, float]:
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        start = perf_counter()
        connection.request("POST", "/")
        with connection.getresponse() as response:
            first = response.read(1)
            ttft_ms = (perf_counter() - start) * 1000 if first else None
            body = first + response.read()
            elapsed_ms = (perf_counter() - start) * 1000
            return response.status, body.decode("utf-8"), ttft_ms, elapsed_ms
    finally:
        connection.close()


class LocalComparison:
    """Serve sequential measurements on an ephemeral IPv4 loopback port."""

    def __init__(self) -> None:
        self._server: _ComparisonServer | None = None

    def __enter__(self) -> LocalComparison:
        self._server = _ComparisonServer(("127.0.0.1", 0), _ComparisonHandler)
        self._server.timeout = 120
        return self

    def __exit__(self, *exc_info: object) -> None:
        assert self._server is not None
        self._server.server_close()
        self._server = None

    def measure(
        self, arm: str, produce: Callable[[int], Iterator[str]], allowed: Set[str]
    ) -> Measurement:
        """Call produce with each zero-based attempt and report exact wire output."""
        server = self._server
        if server is None:
            raise RuntimeError("Use LocalComparison as a context manager")
        if arm not in {"gpu", "gateway"}:
            raise ValueError(f"Unknown comparison arm: {arm}")
        if "" in allowed:
            raise ValueError("An allowed response must contain at least one body byte")

        job = _Request(arm, produce, frozenset(allowed))
        server.request_job = job
        try:
            # Keep generation on the caller's thread for both arms.
            with ThreadPoolExecutor(max_workers=1) as executor:
                response = executor.submit(_request_output, server.server_port)
                server.handle_request()
                if job.error is not None:
                    raise job.error
                status, text, ttft_ms, elapsed_ms = response.result()
        finally:
            server.request_job = None

        last_attempt = job.attempts[-1]
        valid = status == 200 and last_attempt["valid"] and text == last_attempt["text"]
        return {
            "ttft_ms": ttft_ms if valid else None,
            "text": text,
            "attempts": job.attempts,
            "elapsed_ms": elapsed_ms,
            "valid": valid,
        }
