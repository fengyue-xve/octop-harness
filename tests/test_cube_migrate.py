"""Exercise the one-off CubeSandbox user-scope workspace migration helpers."""

from __future__ import annotations

import json
import re
import shlex
from types import SimpleNamespace

import pytest
from deepagents.backends.protocol import FileDownloadResponse, FileUploadResponse

from octop_harness.backends import cube_migrate as migrate
from octop_harness.backends.cube_migrate import (
    migrate_backup_prefixes,
    migrate_sandbox_files,
)


class _FakeStorage:
    def __init__(self, files: dict[str, bytes] | None = None, *, fail_downloads: bool = False) -> None:
        self.files = dict(files or {})
        self.fail_downloads = fail_downloads
        self.uploaded: list[tuple[str, bytes]] = []

    def glob_info(self, _pattern: str, path: str = "/") -> list[dict[str, object]]:
        prefix = path.rstrip("/") + "/"
        return [{"path": key, "is_dir": False} for key in sorted(self.files) if key.startswith(prefix)]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        if self.fail_downloads:
            return [FileDownloadResponse(path=path, content=None, error="denied") for path in paths]
        return [
            FileDownloadResponse(
                path=path,
                content=self.files.get(path),
                error=None if path in self.files else "file_not_found",
            )
            for path in paths
        ]

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self.uploaded.extend(files)
        self.files.update(files)
        return [FileUploadResponse(path=path) for path, _ in files]


def test_migrate_backup_prefixes_dry_run_and_apply_are_idempotent() -> None:
    storage = _FakeStorage(
        {
            "/cube-workspaces/u/_shared/SOUL.md": b"soul",
            "/cube-workspaces/u/_shared/skills/demo/SKILL.md": b"skill",
            "/cube-workspaces/u/_shared/keep.txt": b"legacy",
            "/cube-workspaces/u/agent-a/keep.txt": b"existing",
        }
    )
    targets = {
        "agent-a": "/cube-workspaces/u/agent-a",
        "agent-b": "/cube-workspaces/u/agent-b",
    }

    plan = migrate_backup_prefixes(
        storage,
        legacy_prefix="/cube-workspaces/u/_shared",
        targets=targets,
        dry_run=True,
    )
    assert plan.ok
    assert (plan.planned, plan.copied, plan.skipped) == (5, 0, 1)
    assert storage.uploaded == []
    assert storage.files["/cube-workspaces/u/agent-a/keep.txt"] == b"existing"

    applied = migrate_backup_prefixes(
        storage,
        legacy_prefix="/cube-workspaces/u/_shared",
        targets=targets,
        dry_run=False,
    )
    assert applied.ok
    assert (applied.copied, applied.skipped) == (5, 1)
    assert storage.files["/cube-workspaces/u/agent-a/SOUL.md"] == b"soul"
    assert storage.files["/cube-workspaces/u/agent-a/skills/demo/SKILL.md"] == b"skill"
    assert storage.files["/cube-workspaces/u/agent-a/keep.txt"] == b"existing"
    assert storage.files["/cube-workspaces/u/agent-b/SOUL.md"] == b"soul"
    assert storage.files["/cube-workspaces/u/agent-b/keep.txt"] == b"legacy"
    # Legacy keys stay untouched.
    assert storage.files["/cube-workspaces/u/_shared/SOUL.md"] == b"soul"

    rerun = migrate_backup_prefixes(
        storage,
        legacy_prefix="/cube-workspaces/u/_shared",
        targets=targets,
        dry_run=False,
    )
    assert rerun.ok
    assert (rerun.copied, rerun.skipped) == (0, 6)


def test_migrate_backup_prefixes_reports_read_failures() -> None:
    storage = _FakeStorage(
        {"/backup/old/a.txt": b"a"},
        fail_downloads=True,
    )
    result = migrate_backup_prefixes(
        storage,
        legacy_prefix="/backup/old",
        targets={"agent-a": "/backup/new/u/agent-a"},
        dry_run=False,
    )
    assert not result.ok
    assert result.failed == 1
    assert "cannot read /backup/old/a.txt" in result.errors[0]
    assert storage.files == {"/backup/old/a.txt": b"a"}


class _FakeShellSandbox:
    """Enough shell semantics for migrate_sandbox_files."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.commands: list[str] = []

    def execute(self, command: str, *, timeout: int | None = None) -> SimpleNamespace:
        del timeout
        self.commands.append(command)
        if command.startswith("find "):
            lines = [
                path
                for path in sorted(self.files)
                if not path.startswith("/srv/ws/agents/") and not path.startswith("/srv/ws/.octop/")
            ]
            return SimpleNamespace(output="\n".join(lines), exit_code=0)
        if command.startswith("test -e "):
            path = shlex.split(command)[-1]
            return SimpleNamespace(output="", exit_code=0 if path in self.files else 1)
        dest_match = re.search(r"\[ -e ([^ ]+) \]", command)
        assert dest_match is not None
        dest = dest_match.group(1)
        if dest in self.files:
            return SimpleNamespace(output="SKIP\n", exit_code=0)
        copy_match = re.search(r"cp -a -- ([^ ]+) ([^ ]+)", command)
        assert copy_match is not None
        src, target = copy_match.group(1), copy_match.group(2)
        self.files[target] = self.files[src]
        return SimpleNamespace(output="COPIED\n", exit_code=0)


def test_migrate_sandbox_files_copies_legacy_files_without_overwriting() -> None:
    sandbox = _FakeShellSandbox(
        {
            "/srv/ws/SOUL.md": b"soul",
            "/srv/ws/notes/a.txt": b"note",
            "/srv/ws/agents/old/ignore.txt": b"ignore",
            "/srv/ws/.octop/restored/agent-a.json": b"{}",
            "/srv/ws/agents/agent-a/notes/a.txt": b"keep",
        }
    )
    agents = ["agent-a", "agent-b"]

    plan = migrate_sandbox_files(sandbox, base_path="/srv/ws", agents=agents, dry_run=True)
    assert plan.ok
    assert (plan.planned, plan.skipped) == (3, 1)
    assert not any("cp -a --" in command for command in sandbox.commands)

    applied = migrate_sandbox_files(sandbox, base_path="/srv/ws", agents=agents, dry_run=False)
    assert applied.ok
    assert (applied.copied, applied.skipped) == (3, 1)
    assert sandbox.files["/srv/ws/agents/agent-a/notes/a.txt"] == b"keep"
    assert sandbox.files["/srv/ws/agents/agent-a/SOUL.md"] == b"soul"
    assert sandbox.files["/srv/ws/agents/agent-b/notes/a.txt"] == b"note"
    assert "/srv/ws/agents/agent-a/agents/old/ignore.txt" not in sandbox.files
    assert "/srv/ws/agents/agent-a/.octop/restored/agent-a.json" not in sandbox.files
    assert sandbox.files["/srv/ws/SOUL.md"] == b"soul"

    rerun = migrate_sandbox_files(sandbox, base_path="/srv/ws", agents=agents, dry_run=False)
    assert rerun.ok
    assert (rerun.copied, rerun.skipped) == (0, 4)


def test_cli_dry_run_reports_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    storage = _FakeStorage({"/cube-workspaces/u/_shared/a.txt": b"a"})
    monkeypatch.setattr("octop_harness.backends.resolve_backend", lambda spec, **_kwargs: storage)
    code = migrate.run(
        [
            "--user",
            "u",
            "--agent",
            "agent-a",
            "--backup-spec",
            '{"type": "fake"}',
            "--from-prefix",
            "/cube-workspaces/u/_shared",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": True,
        "dry_run": True,
        "copied": 0,
        "planned": 1,
        "skipped": 0,
        "failed": 0,
        "errors": [],
    }
    assert storage.uploaded == []
