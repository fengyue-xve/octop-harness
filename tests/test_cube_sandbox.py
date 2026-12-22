"""Exercise CubeSandbox through the public backend resolver with mock SDKs."""

from __future__ import annotations

import base64
import dataclasses
import json
import multiprocessing
import os
import posixpath
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, call

import pytest
from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    FileDownloadResponse,
    FileUploadResponse,
)

from octop_harness.backends import CubeSandbox, resolve_backend, spec_supports_execution
from octop_harness.backends import cube_sandbox as backend
from octop_harness.backends.cube_workspace import CubeWorkspaceBackup, CubeWorkspaceError


class MockCommandExitError(Exception):
    stdout = "partial"
    stderr = "failed"
    exit_code = 7


class MockTimeoutError(Exception):
    pass


class MockNotFoundError(Exception):
    pass


@pytest.fixture
def sandbox() -> Mock:
    mock = Mock(sandbox_id="cube-test")
    mock.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
    mock.files.read.return_value = bytearray(b"\x89\x00")
    return mock


def test_resolve_and_run(sandbox: Mock) -> None:
    spec = {"type": "cubesandbox", "sandbox": sandbox, "command_timeout": 45}
    remote = resolve_backend(spec)
    assert isinstance(remote, CubeSandbox)
    assert remote.sandbox_fs and remote.virtual_mode and spec_supports_execution(spec)
    sandbox.commands.run.return_value = SimpleNamespace(stdout="out\n", stderr="err\n", exit_code=3)
    response = remote.execute("test command")
    assert (response.output, response.exit_code) == ("out\nerr", 3)
    assert sandbox.commands.run.call_args_list[0] == call("mkdir -p -- /workspace", timeout=45)
    assert sandbox.commands.run.call_args_list[-1] == call("cd -- /workspace || exit $?\ntest command", timeout=45)


def test_binary_io_and_path_errors(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    assert [r.error for r in remote.upload_files([("/a/b.png", b"\x89\x00"), ("../escape", b"x")])] == [
        None,
        INVALID_PATH,
    ]
    sandbox.files.write.assert_called_once_with("/workspace/a/b.png", b"\x89\x00")
    response = remote.download_files(["/a/b.png", "/a/../etc", "//a", "/a\x00z"])
    assert response[0].content == b"\x89\x00"
    assert [r.error for r in response] == [None, INVALID_PATH, INVALID_PATH, INVALID_PATH]
    sandbox.files.read.assert_called_once_with("/workspace/a/b.png", format="bytes")


def test_uploads_land_in_the_guest_workspace(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    uploaded = remote.upload_files([("/inbound/note.txt", b"hi"), ("/workspace/keep.txt", b"ok")])
    assert [item.error for item in uploaded] == [None, None]
    assert sandbox.files.write.call_args_list == [
        call("/workspace/inbound/note.txt", b"hi"),
        call("/workspace/keep.txt", b"ok"),
    ]
    assert remote.download_files(["/inbound/note.txt"])[0].content == b"\x89\x00"
    sandbox.files.read.assert_called_with("/workspace/inbound/note.txt", format="bytes")


def test_file_errors_and_quoted_mutations(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.files.read.side_effect = [IsADirectoryError(), FileNotFoundError(), PermissionError()]
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=1)
    assert [r.error for r in remote.download_files(["/dir", "/missing", "/denied"])] == [
        IS_DIRECTORY,
        FILE_NOT_FOUND,
        PERMISSION_DENIED,
    ]
    sandbox.commands.run.return_value.exit_code = 0
    remote.mkdir_path("/a b")
    remote.move_path("/a b/x", "/new dir/y")
    remote.delete_path("/new dir")
    assert sandbox.commands.run.call_args_list[-3:] == [
        call("cd -- /workspace || exit $?\nmkdir -p -- '/workspace/a b'", timeout=120),
        call(
            "cd -- /workspace || exit $?\n"
            "mkdir -p -- '/workspace/new dir' && mv -- '/workspace/a b/x' '/workspace/new dir/y'",
            timeout=120,
        ),
        call("cd -- /workspace || exit $?\nrm -rf -- '/workspace/new dir'", timeout=120),
    ]
    with pytest.raises(ValueError, match=r"workspace root"):
        remote.delete_path("/")


def test_native_missing_optional_file(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.files.read.side_effect = RuntimeError(
        "Failed to read /workspace/SOUL.md: path '/workspace/SOUL.md' does not exist"
    )
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=1)
    assert remote.download_files(["/SOUL.md"])[0].error == FILE_NOT_FOUND


def test_native_is_preferred_and_e2b_is_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    mocked = Mock(__name__="e2b")
    calls = []

    def load(name: str) -> Mock:
        calls.append(name)
        if name == "cubesandbox":
            raise ModuleNotFoundError(name=name)
        return mocked

    monkeypatch.setattr(backend.importlib, "import_module", load)
    assert backend._load_sdk(None) is mocked
    assert calls == ["cubesandbox", "e2b"]


def test_e2b_command_exit_and_timeout(monkeypatch: pytest.MonkeyPatch, sandbox: Mock) -> None:
    sdk = SimpleNamespace(
        __name__="e2b",
        Sandbox=Mock(),
        CommandExitException=MockCommandExitError,
        TimeoutException=MockTimeoutError,
    )
    sdk.Sandbox.create.return_value = sandbox
    monkeypatch.setattr(backend, "_load_sdk", lambda _: sdk)
    remote = CubeSandbox(api_url="https://cube.example", template="base")
    sdk.Sandbox.create.assert_called_once_with(
        api_url="https://cube.example",
        template="base",
        timeout=300,
        metadata=None,
        lifecycle={"on_timeout": "pause", "auto_resume": True},
    )
    sandbox.commands.run.side_effect = [MockCommandExitError(), MockTimeoutError()]
    assert remote.execute("failed").output == "partial\nfailed"
    timeout = remote.execute("slow", timeout=2)
    assert timeout.exit_code == 124
    assert timeout.output == "Command timed out after 2s"


@pytest.fixture
def managed_sdk(monkeypatch: pytest.MonkeyPatch, sandbox: Mock) -> Mock:
    lock = Lock()

    @contextmanager
    def creation_lock(_dsn: str, _identity: dict[str, str]):
        with lock:
            yield

    sdk = Mock(__name__="cubesandbox", SandboxNotFoundError=MockNotFoundError)
    records = []

    def create(**kwargs: object) -> Mock:
        records.append({"sandboxID": sandbox.sandbox_id, "metadata": kwargs["metadata"]})
        return sandbox

    sdk.Sandbox.create.side_effect = create
    sdk.Sandbox.list_v2.side_effect = lambda **_: list(records)
    sdk.Sandbox.connect.return_value = sandbox
    monkeypatch.setattr(backend, "_load_sdk", lambda _: sdk)
    monkeypatch.setattr(backend, "_creation_lock", creation_lock)
    return sdk


def _open_managed() -> CubeSandbox:
    return CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture")


def test_concurrent_open_and_reload_reuse_one_sandbox(managed_sdk: Mock, sandbox: Mock) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        one, two = list(pool.map(lambda _: _open_managed(), range(2)))
    assert one.id == two.id
    assert managed_sdk.Sandbox.create.call_count == 1
    assert managed_sdk.Sandbox.create.call_args.kwargs["metadata"] == {
        "octop_user": "user",
        "octop_agent": "agent",
        "octop_scope": "agent",
    }
    one.close()
    sandbox.close.assert_called_once()
    sandbox.kill.assert_not_called()
    assert _open_managed().download_files(["/marker"])[0].content == b"\x89\x00"
    two.destroy()
    sandbox.kill.assert_called_once()


def test_missing_sandbox_is_recreated_and_workspace_restored(managed_sdk: Mock) -> None:
    _open_managed().close()
    managed_sdk.Sandbox.connect.side_effect = MockNotFoundError()
    restore = Mock()
    remote = CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture", restore_workspace=restore)
    assert managed_sdk.Sandbox.create.call_count == 2
    restore.assert_called_once_with(remote)


def test_connect_errors_do_not_duplicate_sandbox(managed_sdk: Mock) -> None:
    _open_managed().close()
    managed_sdk.Sandbox.connect.side_effect = PermissionError("denied")
    with pytest.raises(PermissionError, match=r"denied"):
        _open_managed()
    assert managed_sdk.Sandbox.create.call_count == 1


def test_reuse_only_never_creates_a_sandbox(managed_sdk: Mock) -> None:
    with pytest.raises(backend.CubeSandboxMissingError, match=r"No CubeSandbox"):
        CubeSandbox(octop_user="user", octop_agent="agent", lock_dsn="fixture", reuse_only=True)
    managed_sdk.Sandbox.create.assert_not_called()


def _postgres_worker(dsn: str, state: Path, barrier: Barrier) -> None:
    sdk = Mock(__name__="cubesandbox")

    def discover(**_kwargs: object) -> list[dict[str, object]]:
        return json.loads(state.read_text(encoding="utf-8")) if state.exists() else []

    def create(**kwargs: object) -> Mock:
        with state.with_suffix(".created").open("a", encoding="utf-8") as log:
            log.write("create\n")
        time.sleep(0.2)
        records = discover()
        records.append({"sandboxID": "cube-test", "metadata": kwargs["metadata"]})
        state.write_text(json.dumps(records), encoding="utf-8")
        created = Mock(sandbox_id="cube-test")
        created.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
        return created

    sdk.Sandbox.list_v2.side_effect = discover
    sdk.Sandbox.create.side_effect = create
    connected = Mock(sandbox_id="cube-test")
    connected.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)
    sdk.Sandbox.connect.return_value = connected
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backend, "_load_sdk", lambda _: sdk)
        barrier.wait(timeout=10)
        CubeSandbox(octop_user=state.parent.name, octop_agent="agent", lock_dsn=dsn).close()


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_DSN"), reason="requires a disposable Postgres test database")
def test_postgres_lock_serializes_processes(tmp_path: Path) -> None:
    pytest.importorskip("psycopg")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    state = tmp_path / "sandboxes.json"
    dsn = os.environ["TEST_POSTGRES_DSN"]
    workers = [ctx.Process(target=_postgres_worker, args=(dsn, state, barrier)) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(20)
        assert [worker.exitcode for worker in workers] == [0, 0]
        assert state.with_suffix(".created").read_text(encoding="utf-8").splitlines() == ["create"]
        assert len(json.loads(state.read_text(encoding="utf-8"))) == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


def test_execute_guards_compound_commands_on_cd_failure(sandbox: Mock, tmp_path: Path) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    for compound in ("echo one; echo two", "false || echo fallback", "echo bg & wait", "echo a\necho b"):
        remote.execute(compound)
        assert sandbox.commands.run.call_args == call(f"cd -- /workspace || exit $?\n{compound}", timeout=120)

    # Verify the wrapper aborts before executing compound tails when cd fails.
    missing_dir = tmp_path / "does-not-exist"
    marker = tmp_path / "ran.txt"
    script = f"cd -- {missing_dir} || exit $?\nfalse || echo leaked > {marker}; echo also > {marker}"
    proc = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert not marker.exists()


def test_map_path_and_to_virtual_path_edge_cases(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)

    assert remote._map_path(".env") == "/workspace/.env"
    assert remote._map_path("./.env") == "/workspace/.env"
    assert remote._map_path("././.gitignore") == "/workspace/.gitignore"
    assert remote._map_path("/.env") == "/workspace/.env"
    assert remote._map_path(".") == "/workspace"
    assert remote._map_path("./") == "/workspace"
    assert remote._map_path("./.") == "/workspace"
    assert remote._map_path("/") == "/workspace"
    assert remote._map_path("/workspace") == "/workspace"
    assert remote._map_path("/workspace/") == "/workspace"
    assert remote._map_path("/workspace/sub/file.txt") == "/workspace/sub/file.txt"
    assert remote._map_path("/workspace2/file.txt") == "/workspace/workspace2/file.txt"

    for invalid in ("../escape", "/a/../b", "//a", "/a\x00b", "a\\b"):
        with pytest.raises(ValueError, match="Invalid sandbox path"):
            remote._map_path(invalid)

    assert remote._to_virtual_path(".env") == "/.env"
    assert remote._to_virtual_path("./.env") == "/.env"
    assert remote._to_virtual_path("././.gitignore") == "/.gitignore"
    assert remote._to_virtual_path("/workspace/.env") == "/.env"
    assert remote._to_virtual_path("/workspace") == "/"
    assert remote._to_virtual_path("/workspace/") == "/"
    assert remote._to_virtual_path(".") == "/"
    assert remote._to_virtual_path("./") == "/"
    assert remote._to_virtual_path("./.") == "/"
    assert remote._to_virtual_path("") == "/"
    assert remote._to_virtual_path("/workspace/dir/file.txt") == "/dir/file.txt"
    assert remote._to_virtual_path("/etc/hosts") == "/etc/hosts"
    assert remote._to_virtual_path("/workspace2/file.txt") == "/workspace2/file.txt"


def test_rewrite_entry_path_handles_mutable_and_immutable_entries(sandbox: Mock) -> None:
    @dataclasses.dataclass(frozen=True)
    class FrozenEntry:
        path: str
        is_dir: bool = False

    class NamedEntry(NamedTuple):
        path: str
        line: int

    class ReadOnlyEntry:
        @property
        def path(self) -> str:
            return "/workspace/.env"

    remote = CubeSandbox(sandbox=sandbox)

    assert remote._rewrite_entry_path({"path": "/workspace/.env", "is_dir": False}) == {
        "path": "/.env",
        "is_dir": False,
    }
    ns = SimpleNamespace(path="/workspace/sub/a.txt", is_dir=False)
    rewritten_ns = remote._rewrite_entry_path(ns)
    assert rewritten_ns is ns
    assert rewritten_ns.path == "/sub/a.txt"

    frozen = FrozenEntry(path="/workspace/.gitignore", is_dir=False)
    assert remote._rewrite_entry_path(frozen) == FrozenEntry(path="/.gitignore", is_dir=False)

    named = NamedEntry(path="/workspace/src/main.py", line=3)
    assert remote._rewrite_entry_path(named) == NamedEntry(path="/src/main.py", line=3)

    with pytest.raises(AttributeError):
        remote._rewrite_entry_path(ReadOnlyEntry())


@pytest.mark.asyncio
async def test_ls_glob_grep_and_async_wrappers_rewrite_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)

    # ls / als
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"path": "/workspace/.env", "is_dir": false}\n{"path": "/workspace/sub", "is_dir": true}\n',
        stderr="",
        exit_code=0,
    )
    ls_res = remote.ls("/")
    assert ls_res.error is None
    assert ls_res.entries == [{"path": "/.env", "is_dir": False}, {"path": "/sub", "is_dir": True}]
    assert "cd -- /workspace || exit $?\n" in sandbox.commands.run.call_args.args[0]

    als_res = await remote.als("/sub")
    assert als_res.entries == [{"path": "/.env", "is_dir": False}, {"path": "/sub", "is_dir": True}]

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"error": "not_found"}\n',
        stderr="",
        exit_code=0,
    )
    ls_err = remote.ls("/missing")
    assert ls_err.entries is None
    assert ls_err.error is not None

    # glob / aglob (including truncated metadata preservation)
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=(
            '{"path": ".env", "is_dir": false}\n{"path": "src/app.py", "is_dir": false}\n{"warning": "time_limit"}\n'
        ),
        stderr="",
        exit_code=0,
    )
    glob_res = remote.glob("*", "/")
    assert glob_res.error is None
    assert glob_res.matches == [{"path": "/.env", "is_dir": False}, {"path": "/src/app.py", "is_dir": False}]
    assert glob_res.truncated is True
    assert glob_res.truncation_reason == "budget"

    aglob_res = await remote.aglob("*.py", "/src")
    assert aglob_res.matches == [{"path": "/src/.env", "is_dir": False}, {"path": "/src/src/app.py", "is_dir": False}]

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout='{"error": "permission_denied"}\n',
        stderr="",
        exit_code=0,
    )
    glob_err = remote.glob("*", "/secret")
    assert glob_err.matches is None
    assert glob_err.error is not None

    # grep / agrep
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout="/workspace/.env\x001:KEY=VAL\n/workspace/src/app.py\x004:KEY = 1\n",
        stderr="",
        exit_code=0,
    )
    grep_res = remote.grep("KEY", max_count=1)
    assert grep_res.error is None
    assert grep_res.truncated is True
    assert grep_res.matches == [{"path": "/.env", "line": 1, "text": "KEY=VAL"}]
    assert "/workspace" in sandbox.commands.run.call_args.args[0]

    agrep_res = await remote.agrep("KEY", path="/src")
    assert agrep_res.error is None
    assert agrep_res.truncated is False
    assert agrep_res.matches == [
        {"path": "/.env", "line": 1, "text": "KEY=VAL"},
        {"path": "/src/app.py", "line": 4, "text": "KEY = 1"},
    ]
    assert "/workspace/src" in sandbox.commands.run.call_args.args[0]

    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="No such file or directory", exit_code=2)
    grep_err = remote.grep("KEY", path="/missing")
    assert grep_err.matches is None
    assert grep_err.error is not None


@pytest.mark.asyncio
async def test_delete_and_adelete_map_workspace_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    sandbox.commands.run.return_value = SimpleNamespace(stdout="", stderr="", exit_code=0)

    del_res = remote.delete("/.env")
    assert del_res.error is None
    assert del_res.path == "/workspace/.env"
    assert sandbox.commands.run.call_args_list[-2:] == [
        call("cd -- /workspace || exit $?\ntest -e /workspace/.env || test -L /workspace/.env", timeout=120),
        call("cd -- /workspace || exit $?\nrm -rf /workspace/.env", timeout=120),
    ]

    adel_res = await remote.adelete("./notes/a.txt")
    assert adel_res.error is None
    assert adel_res.path == "/workspace/notes/a.txt"
    assert sandbox.commands.run.call_args_list[-2:] == [
        call(
            "cd -- /workspace || exit $?\ntest -e /workspace/notes/a.txt || test -L /workspace/notes/a.txt",
            timeout=120,
        ),
        call("cd -- /workspace || exit $?\nrm -rf /workspace/notes/a.txt", timeout=120),
    ]


def test_stat_and_bounded_reads_map_workspace_paths(sandbox: Mock) -> None:
    remote = CubeSandbox(sandbox=sandbox)
    expected_b64 = base64.b64encode(b"/workspace/inbound/note.txt").decode("ascii")

    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=json.dumps({"size": 5, "is_dir": False, "mtime": 1.0}),
        stderr="",
        exit_code=0,
    )
    assert remote.stat_file("/inbound/note.txt") == {"size": 5, "is_dir": False, "mtime": 1.0}
    assert expected_b64 in sandbox.commands.run.call_args.args[0]

    payload_b64 = base64.b64encode(b"hello").decode("ascii")
    sandbox.commands.run.return_value = SimpleNamespace(
        stdout=json.dumps({"b64": payload_b64, "eof": True, "size": 5}),
        stderr="",
        exit_code=0,
    )
    assert remote.read_bytes_range("./inbound/note.txt", max_bytes=16) == b"hello"
    assert expected_b64 in sandbox.commands.run.call_args.args[0]
    assert remote.read_text_bounded("/inbound/note.txt", limit=100) == "hello"
    assert expected_b64 in sandbox.commands.run.call_args.args[0]

    assert remote.stat_file("../escape") is None
    assert remote.read_bytes_range("../escape", max_bytes=16) is None
    assert remote.read_text_bounded("../escape") is None


class _DictStorage:
    """Minimal object storage used by user-scope restore tests."""

    def __init__(self, files: dict[str, bytes] | None = None, *, fail_downloads: bool = False) -> None:
        self.files = dict(files or {})
        self.fail_downloads = fail_downloads
        self.download_calls = 0

    def glob_info(self, _pattern: str, path: str = "/") -> list[dict[str, object]]:
        prefix = path.rstrip("/") + "/"
        return [{"path": key, "is_dir": False} for key in sorted(self.files) if key.startswith(prefix)]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        self.download_calls += 1
        if self.fail_downloads:
            return [FileDownloadResponse(path=path, content=None, error="storage unavailable") for path in paths]
        return [
            FileDownloadResponse(
                path=path,
                content=self.files.get(path),
                error=None if path in self.files else "file_not_found",
            )
            for path in paths
        ]

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self.files.update(files)
        return [FileUploadResponse(path=path) for path, _ in files]


class _WorkspaceFiles:
    def __init__(self, sandbox: _WorkspaceSandbox) -> None:
        self._sandbox = sandbox

    def read(self, path: str, *, format: str = "bytes") -> bytes:
        del format
        if path not in self._sandbox.store:
            raise FileNotFoundError(path)
        return self._sandbox.store[path]

    def write(self, path: str, content: bytes) -> None:
        self._sandbox.store[path] = bytes(content)


class _WorkspaceCommands:
    def __init__(self, sandbox: _WorkspaceSandbox) -> None:
        self._sandbox = sandbox

    def run(self, command: str, timeout: int | None = None) -> SimpleNamespace:
        del timeout
        self._sandbox.commands_run.append(command)
        tokens = shlex.split(command)
        if tokens[:2] == ["mkdir", "-p"]:
            path = tokens[-1]
            while path not in {"/", ""}:
                self._sandbox.dirs.add(path)
                path = posixpath.dirname(path)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        if tokens[:1] == ["rmdir"]:
            path = tokens[-1].rstrip("/")
            occupied = any(key == path or key.startswith(path + "/") for key in self._sandbox.store) or any(
                d.startswith(path + "/") for d in self._sandbox.dirs
            )
            if occupied or path not in self._sandbox.dirs:
                return SimpleNamespace(stdout="", stderr="not empty", exit_code=1)
            self._sandbox.dirs.discard(path)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        if tokens[:1] == ["rm"]:
            path = tokens[-1].rstrip("/")
            for key in [k for k in self._sandbox.store if k == path or k.startswith(path + "/")]:
                del self._sandbox.store[key]
            self._sandbox.dirs = {d for d in self._sandbox.dirs if d != path and not d.startswith(path + "/")}
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        if tokens[:1] == ["mv"]:
            src, dest = tokens[2].rstrip("/"), tokens[3].rstrip("/")
            for key in [k for k in self._sandbox.store if k == src or k.startswith(src + "/")]:
                value = self._sandbox.store.pop(key)
                self._sandbox.store[dest + key[len(src) :]] = value
            self._sandbox.dirs = {d for d in self._sandbox.dirs if d != src and not d.startswith(src + "/")}
            self._sandbox.dirs.add(dest)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)
        return SimpleNamespace(stdout="", stderr="", exit_code=0)


class _WorkspaceSandbox:
    sandbox_id = "cube-workspace-restore"

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.dirs: set[str] = set()
        self.commands_run: list[str] = []
        self.kill_count = 0
        self.files = _WorkspaceFiles(self)
        self.commands = _WorkspaceCommands(self)

    def kill(self) -> None:
        self.kill_count += 1


class _WorkspaceSdkState:
    def __init__(self) -> None:
        self.sandbox = _WorkspaceSandbox()
        self.records: list[dict[str, object]] = []
        self.create_count = 0

    def record_existing(self) -> None:
        self.records.append(
            {
                "sandboxID": self.sandbox.sandbox_id,
                "metadata": {"octop_user": "alice", "octop_agent": "agent-a", "octop_scope": "user"},
            }
        )


@pytest.fixture
def workspace_managed_sdk(monkeypatch: pytest.MonkeyPatch) -> _WorkspaceSdkState:
    lock = Lock()
    state = _WorkspaceSdkState()
    sandbox = state.sandbox

    @contextmanager
    def creation_lock(_dsn: str, _identity: dict[str, str]):
        with lock:
            yield

    def create(**kwargs: object) -> _WorkspaceSandbox:
        state.create_count += 1
        state.records.append({"sandboxID": sandbox.sandbox_id, "metadata": kwargs["metadata"]})
        return sandbox

    sdk = SimpleNamespace(
        __name__="cubesandbox",
        SandboxNotFoundError=MockNotFoundError,
        Config=lambda **kwargs: SimpleNamespace(**kwargs),
        Sandbox=SimpleNamespace(
            create=create,
            list_v2=lambda **_: list(state.records),
            connect=lambda *_args, **_kwargs: sandbox,
        ),
    )
    monkeypatch.setattr(backend, "_load_sdk", lambda _: sdk)
    monkeypatch.setattr(backend, "_creation_lock", creation_lock)
    return state


def _user_backend(agent: str, storage: _DictStorage, state: _WorkspaceSdkState) -> CubeSandbox:
    return CubeSandbox(
        octop_user="alice",
        octop_agent=agent,
        octop_scope="user",
        lock_dsn="fixture",
        workspace_backup=CubeWorkspaceBackup(
            storage=storage,
            prefix=f"/cube-workspaces/alice/{agent}",
            sandbox_dir=f"/workspace/agents/{agent}",
        ),
    )


def test_user_scope_restores_each_agent_lazily_in_shared_sandbox(
    workspace_managed_sdk: _WorkspaceSdkState,
) -> None:
    state = workspace_managed_sdk
    storage_a = _DictStorage({"/cube-workspaces/alice/agent-a/notes/a.txt": b"A"})
    storage_b = _DictStorage({"/cube-workspaces/alice/agent-b/notes/b.txt": b"B"})

    first = _user_backend("agent-a", storage_a, state)
    assert first.sandbox_workspace_dir == "/workspace/agents/agent-a"
    assert state.create_count == 1
    assert state.sandbox.store["/workspace/agents/agent-a/notes/a.txt"] == b"A"
    assert state.sandbox.store.get("/workspace/.octop/restored/agent-a.json")

    second = _user_backend("agent-b", storage_b, state)
    assert second.sandbox_workspace_dir == "/workspace/agents/agent-b"
    assert state.create_count == 1
    assert state.sandbox.store["/workspace/agents/agent-a/notes/a.txt"] == b"A"
    assert state.sandbox.store["/workspace/agents/agent-b/notes/b.txt"] == b"B"
    assert state.sandbox.store.get("/workspace/.octop/restored/agent-b.json")

    # A later attach reuses the marker instead of downloading the backup again.
    _user_backend("agent-a", storage_a, state)
    assert storage_a.download_calls == 1
    first.close()
    second.close()


def test_user_scope_restore_does_not_overwrite_non_empty_workspace(
    workspace_managed_sdk: _WorkspaceSdkState,
) -> None:
    state = workspace_managed_sdk
    state.record_existing()
    state.sandbox.store["/workspace/agents/agent-a/existing.txt"] = b"keep"
    state.sandbox.store["/workspace/legacy.txt"] = b"legacy"
    storage = _DictStorage({"/cube-workspaces/alice/agent-a/from-backup.txt": b"old"})

    _user_backend("agent-a", storage, state).close()

    assert state.sandbox.store["/workspace/agents/agent-a/existing.txt"] == b"keep"
    assert "/workspace/agents/agent-a/from-backup.txt" not in state.sandbox.store
    assert state.sandbox.store["/workspace/legacy.txt"] == b"legacy"
    assert state.sandbox.store.get("/workspace/.octop/restored/agent-a.json")
    assert storage.download_calls == 0


def test_user_scope_restore_failure_keeps_existing_sandbox_and_retries(
    workspace_managed_sdk: _WorkspaceSdkState,
) -> None:
    state = workspace_managed_sdk
    state.record_existing()
    storage = _DictStorage(
        {"/cube-workspaces/alice/agent-a/notes/a.txt": b"A"},
        fail_downloads=True,
    )

    with pytest.raises(CubeWorkspaceError, match="cannot read"):
        _user_backend("agent-a", storage, state)

    assert state.sandbox.kill_count == 0
    assert state.create_count == 0
    assert "/workspace/agents/agent-a/notes/a.txt" not in state.sandbox.store
    assert not any(key.startswith("/workspace/.octop/staging/agent-a") for key in state.sandbox.store)
    assert "/workspace/.octop/restored/agent-a.json" not in state.sandbox.store

    storage.fail_downloads = False
    _user_backend("agent-a", storage, state).close()
    assert state.sandbox.store["/workspace/agents/agent-a/notes/a.txt"] == b"A"
    assert state.sandbox.store.get("/workspace/.octop/restored/agent-a.json")


def test_user_scope_restore_failure_on_new_sandbox_destroys_it(
    workspace_managed_sdk: _WorkspaceSdkState,
) -> None:
    state = workspace_managed_sdk
    storage = _DictStorage({"/cube-workspaces/alice/agent-a/a.txt": b"A"}, fail_downloads=True)
    with pytest.raises(CubeWorkspaceError, match="cannot read"):
        _user_backend("agent-a", storage, state)
    assert state.create_count == 1
    assert state.sandbox.kill_count == 1


def test_reuse_only_skips_user_scope_restore_and_workspace_creation(
    workspace_managed_sdk: _WorkspaceSdkState,
) -> None:
    state = workspace_managed_sdk
    state.record_existing()
    storage = _DictStorage({"/cube-workspaces/alice/agent-a/a.txt": b"A"})
    remote = CubeSandbox(
        octop_user="alice",
        octop_agent="agent-a",
        octop_scope="user",
        lock_dsn="fixture",
        workspace_backup=CubeWorkspaceBackup(
            storage=storage,
            prefix="/cube-workspaces/alice/agent-a",
            sandbox_dir="/workspace/agents/agent-a",
        ),
        reuse_only=True,
    )
    assert remote.sandbox_workspace_dir == "/workspace/agents/agent-a"
    assert "/workspace/agents/agent-a" not in state.sandbox.dirs
    assert storage.download_calls == 0
    assert not state.sandbox.store
