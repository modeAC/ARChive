"""Own one replaceable embedding process for the local web application."""

import hashlib
import logging
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from functools import cache
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Lock, Thread
from time import monotonic

import psutil

from archive_app.embedding import Embedder
from archive_app.index_staging import StagedRows, process_staged
from archive_app.memory_guard import MIB, check_memory, descendants, kill_worker, process_bytes
from config import config

QUERY_TIMEOUT = 45
INDEX_TIMEOUT = 600


class EmbeddingUnavailable(RuntimeError):
    """A vector operation can be retried after restarting or enabling embeddings."""


def _check_worker_memory(server_pid, worker_pid=None, settings=config):
    # Leave room for the web process and shed this worker before the global guard.
    headroom = check_memory(
        psutil.Process(server_pid),
        include_children=True,
        reserve_extra=256 * MIB,
        limit_margin=128 * MIB,
    )
    if worker_pid is None:
        return headroom
    worker = psutil.Process(worker_pid)
    used = process_bytes(worker)
    for child in descendants(worker):
        try:
            used += process_bytes(child)
        except psutil.NoSuchProcess:
            pass
    limit = settings.embedding_memory_mib * MIB
    if used >= limit:
        raise MemoryError(f"{settings.embedding_model} worker uses {used // MIB} MiB, "
                          f"exceeding its {settings.embedding_memory_mib} MiB launch budget.")
    return min(headroom, limit - used)


def _command(fd):
    return [sys.executable, "-m", "archive_app.embedding_worker", str(fd)]


@cache
def _prepare_conversion():
    """Skip two optional import-time probes in the single-request worker only.

    Docling probes speech recognition hardware and a default Transformers tokenizer.
    We handle documents with our own tokenizer. Restore normal imports before any
    conversion so the standard PDF layout and OCR pipeline can load its models.
    """
    optional = [name for name in ("torch", "transformers") if name not in sys.modules]
    try:
        for name in optional:
            sys.modules[name] = None
        import docling_core.transforms.chunker
        import docling.datamodel.asr_model_specs
    finally:
        for name in optional:
            sys.modules.pop(name, None)


def worker_main(fd):
    os.set_inheritable(fd, False)
    with Connection(fd) as channel:
        try:
            settings = channel.recv()
            server_pid = os.getppid()
            processor = Embedder(settings, memory_check=lambda: _check_worker_memory(
                server_pid, os.getpid(), settings))
            processor.model  # Warm the real model in this process before accepting requests.
            channel.send(("ready", processor.cache_key))
        except EOFError:
            return
        except Exception as exc:
            channel.send(("unavailable", str(exc) or type(exc).__name__))
            return

        while True:
            try:
                method, args, kwargs = channel.recv()
            except EOFError:
                return
            try:
                if method in {"stage_document", "process_document", "process_documents"}:
                    _prepare_conversion()
                if method == "stage_document":
                    path, destination, cache_path = args
                    process_staged(processor, path, StagedRows(destination), cache_path)
                    channel.send(("result", None))
                    continue
                if method not in {"process_document", "process_documents", "process_query"}:
                    raise ValueError("Unknown embedding operation.")
                response = ("result", getattr(processor, method)(*args, **kwargs))
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                if isinstance(exc, MemoryError) or "out of memory" in message.lower():
                    channel.send(("unavailable", message))
                    return
                response = ("invalid" if isinstance(exc, ValueError) else "error", message)
            channel.send(response)


class ManagedEmbedder:
    supports_docx_pages = True

    def __init__(self, settings=config, on_ready=None):
        self.settings = settings
        archive = Path(settings.database_path).resolve()
        self.preference = archive.with_name(f"{archive.name}.history") / "embeddings-enabled"
        self._on_ready = on_ready
        try:
            self._enabled = self.preference.read_text().strip() != "off"
        except FileNotFoundError:
            self._enabled = True
        self._state = "loading" if self._enabled else "off"
        self._message = None
        self._key = "pending:" + hashlib.sha256(repr(settings).encode()).hexdigest()
        self._worker = None
        self._request_deadline = None
        self._lock = Condition(Lock())
        self._calls = Lock()
        self._batches = 0
        self._converted = False
        self._reloading = False

    @property
    def cache_key(self):
        """Creating a revision receipt only needs the cached processor identity."""
        with self._lock:
            return self._key

    def status(self):
        with self._lock:
            return self._status_locked()

    def _status_locked(self):
        status = {"enabled": self._enabled, "state": self._state}
        if self._message:
            status["message"] = self._message
        return status

    def start(self):
        with self._lock:
            if self._enabled and self._worker is None:
                self._start_locked()

    def set_enabled(self, enabled):
        with self._lock:
            if self._enabled != enabled:
                self.preference.parent.mkdir(parents=True, exist_ok=True)
                temp = None
                try:
                    with NamedTemporaryFile(
                        mode="w", dir=self.preference.parent, delete=False
                    ) as file:
                        temp = Path(file.name)
                        file.write("on\n" if enabled else "off\n")
                    temp.replace(self.preference)
                finally:
                    if temp:
                        temp.unlink(missing_ok=True)
                self._enabled = enabled
            if enabled:
                if self._worker is None:
                    self._start_locked()
            else:
                self._stop_locked("off")
            return self._status_locked()

    def close(self):
        with self._lock:
            self._stop_locked("off")

    @contextmanager
    def indexing(self):
        """Release conversion libraries once all overlapping import jobs finish."""
        with self._lock:
            self._batches += 1
        try:
            yield
        finally:
            # Never interrupt a query or restart a worker the user took offline.
            with self._calls, self._lock:
                self._batches -= 1
                if not self._batches and self._converted and self._state == "ready":
                    self._stop_locked("loading")
                    self._start_locked()
                    self._reloading = self._worker is not None

    def _start_locked(self):
        self._state, self._message = "loading", None
        process = channel = None
        try:
            _check_worker_memory(os.getpid())
            parent, child = socket.socketpair()
            with child:
                channel = Connection(parent.detach())
                fd = child.fileno()
                process = subprocess.Popen(_command(fd), pass_fds=(fd,))
                channel.send(self.settings)
        except (OSError, psutil.Error, MemoryError, ValueError) as exc:
            if channel:
                channel.close()
            if process:
                kill_worker(process.pid)
                process.wait()
            self._state, self._message = "unavailable", str(exc) or type(exc).__name__
            return
        self._worker = process, channel
        Thread(target=self._watch, args=(self._worker,), daemon=True).start()

    def _stop_locked(self, state, message=None):
        self._state, self._message = state, message
        self._request_deadline = None
        self._converted = self._reloading = False
        self._lock.notify_all()
        if self._worker is not None:
            process, channel = self._worker
            self._worker = None
            if process.poll() is None:
                kill_worker(process.pid)
                process.wait()
            channel.close()

    def _watch(self, worker):
        process, channel = worker
        deadline = monotonic() + 300
        while True:
            ready = False
            with self._lock:
                if self._worker is not worker:
                    return
                try:
                    if self._state == "loading" and channel.poll():
                        kind, message = channel.recv()
                        if kind != "ready":
                            self._stop_locked("unavailable", message)
                            return
                        self._key = message
                        self._state = "ready"
                        self._reloading = False
                        self._lock.notify_all()
                        ready = True
                    elif process.poll() is not None:
                        self._stop_locked(
                            "unavailable",
                            "The embedding process stopped. Enable embeddings to retry.",
                        )
                        return
                    elif self._state == "loading" and monotonic() >= deadline:
                        self._stop_locked(
                            "unavailable", "The embedding model took too long to load."
                        )
                        return
                    elif self._request_deadline is not None and monotonic() >= self._request_deadline:
                        self._stop_locked("unavailable", "The embedding request timed out.")
                        return
                    _check_worker_memory(os.getpid(), process.pid, self.settings)
                except (EOFError, OSError, psutil.Error, MemoryError, ValueError) as exc:
                    self._stop_locked("unavailable", str(exc) or "The embedding process stopped.")
                    return
            if ready and self._on_ready:
                try:
                    self._on_ready()
                except Exception:
                    logging.exception("Could not resume history after embeddings loaded")
            try:
                process.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass

    def _unavailable_message(self):
        if self._message:
            return self._message
        if self._state == "off":
            return "Embeddings are off. Enable them to update search."
        if self._state == "loading":
            return "The embedding model is loading. Try again when it is ready."
        return "The embedding process stopped. Enable embeddings to retry."

    def _require_ready_locked(self):
        if self._reloading:
            self._lock.wait_for(lambda: not self._reloading, timeout=QUERY_TIMEOUT)
        if self._state != "ready":
            raise EmbeddingUnavailable(self._unavailable_message())

    def _call(self, method, *args, **kwargs):
        # Web searches can hold a publication lock. Do not make a save wait behind indexing.
        if not self._calls.acquire(blocking=method != "process_query"):
            raise EmbeddingUnavailable("Embeddings are busy. Try again shortly.")
        try:
            with self._lock:
                self._require_ready_locked()
                worker = self._worker
                if method != "process_query":
                    self._converted = True
                timeout = QUERY_TIMEOUT if method == "process_query" else INDEX_TIMEOUT
                self._request_deadline = monotonic() + timeout
            _, channel = worker
            try:
                channel.send((method, args, kwargs))
                kind, value = channel.recv()
            except (EOFError, OSError) as exc:
                with self._lock:
                    if self._worker is worker:
                        self._stop_locked(
                            "unavailable",
                            "The embedding process stopped. Enable embeddings to retry.",
                        )
                    raise EmbeddingUnavailable(self._unavailable_message()) from exc
            with self._lock:
                if self._worker is not worker:
                    raise EmbeddingUnavailable(self._unavailable_message())
                self._request_deadline = None
                if kind == "unavailable":
                    self._stop_locked(kind, value)
                    raise EmbeddingUnavailable(value)
            if kind == "invalid":
                raise ValueError(value)
            if kind != "result":
                raise RuntimeError(value)
            return value
        finally:
            self._calls.release()

    def stage_document(self, path, stage, uri, key, fingerprint, *, cache_path=None):
        from archive_app.index_staging import prepare_stage

        with self._lock:
            self._require_ready_locked()
        prepare_stage(uri, key, fingerprint, cache_path or stage.path)
        self._call("stage_document", path, stage.path, cache_path)
        stage.cache_path = cache_path
        return stage

    def process_query(self, query):
        return self._call("process_query", query)

    def process_document(self, path, **kwargs):
        return self._call("process_document", path, **kwargs)

    def process_documents(self, paths, *, cached_vectors=None):
        return self._call("process_documents", paths, cached_vectors=cached_vectors)


if __name__ == "__main__":
    worker_main(int(sys.argv[1]))
