"""One-off migration helpers for CubeSandbox user-scope workspaces.

Legacy user-scope deployments shared one workspace root and one object-storage
prefix across all of an owner's agents.  Current layouts isolate both per agent:
sandbox files live under ``<base>/agents/<agent>`` and backups under
``<prefix_base>/<user>/<agent>``.

These helpers copy legacy data into the new per-agent locations without
overwriting existing files.  Legacy data is always left in place so operators
can verify the copy and clean it up after a retention period.  They are kept
outside the runtime path and are safe to re-run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import posixpath
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from octop_harness.backends.cube_workspace import (
    DEFAULT_WORKSPACE_BASE,
    DEFAULT_WORKSPACE_PREFIX,
    CubeWorkspaceError,
    default_workspace_prefix,
    normalize_workspace_base,
    validate_path_segment,
)

_EXEC_TIMEOUT = 120


@dataclass
class MigrationResult:
    """Counts and errors from one migration run."""

    copied: int = 0
    planned: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0 and not self.errors


def _run_raw(sandbox: Any, command: str) -> Any:
    """Run an absolute-path shell command without relying on a cwd.

    CubeSandbox.execute() first ``cd``s into the agent workspace, which may not
    exist yet on a legacy shared sandbox.  Migration commands only use absolute
    paths, so bypass that prefix when the backend exposes its raw runner.
    """
    runner = getattr(sandbox, "_run", None)
    if callable(runner):
        return runner(command, timeout=_EXEC_TIMEOUT)
    return sandbox.execute(command, timeout=_EXEC_TIMEOUT)


def _normalize_prefix(value: str, label: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(f"{label} must not be empty")
    if "\x00" in raw or ".." in raw.split("/"):
        raise ValueError(f"{label} contains an invalid prefix")
    normalized = "/" + raw.strip("/")
    if normalized == "/":
        raise ValueError(f"{label} must not be the storage root")
    return normalized


def _list_storage_files(storage: Any, prefix: str) -> list[tuple[str, str]]:
    try:
        entries = storage.glob_info("**/*", path=prefix)
    except Exception as exc:  # storage SDK errors vary by provider
        raise CubeWorkspaceError(f"cannot list {prefix}: {exc}") from exc
    base = prefix.rstrip("/") + "/"
    files: dict[str, str] = {}
    for entry in entries:
        if entry.get("is_dir"):
            continue
        key = str(entry.get("path", ""))
        if not key.startswith(base):
            continue
        relative = key[len(base) :]
        if relative:
            files[relative] = key
    return [(files[relative], relative) for relative in sorted(files)]


def _copy_missing_files(
    storage: Any,
    agent: str,
    missing: list[tuple[str, str, str]],
    *,
    batch_size: int,
    result: MigrationResult,
) -> None:
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        try:
            responses = storage.download_files([source_key for source_key, _, _ in batch])
        except Exception as exc:
            result.failed += len(batch)
            result.errors.append(f"{agent}: cannot read legacy files: {exc}")
            continue
        uploads: list[tuple[str, bytes]] = []
        for (source_key, _, target_key), response in zip(batch, responses, strict=False):
            if response.error or response.content is None:
                result.failed += 1
                result.errors.append(f"cannot read {source_key}: {response.error or 'empty'}")
                continue
            uploads.append((target_key, bytes(response.content)))
        if not uploads:
            continue
        try:
            uploaded = storage.upload_files(uploads)
        except Exception as exc:
            result.failed += len(uploads)
            result.errors.append(f"{agent}: cannot write migrated files: {exc}")
            continue
        for item in uploaded:
            if getattr(item, "error", None):
                result.failed += 1
                result.errors.append(f"cannot write {item.path}: {item.error}")
            else:
                result.copied += 1


def migrate_backup_prefixes(
    storage: Any,
    *,
    legacy_prefix: str,
    targets: dict[str, str],
    dry_run: bool = False,
    batch_size: int = 32,
) -> MigrationResult:
    """Copy one legacy shared backup prefix into per-agent target prefixes."""
    result = MigrationResult()
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    try:
        source_prefix = _normalize_prefix(legacy_prefix, "legacy_prefix")
        normalized_targets = {
            agent: _normalize_prefix(prefix, f"target prefix for {agent}") for agent, prefix in targets.items()
        }
    except ValueError as exc:
        result.failed += 1
        result.errors.append(str(exc))
        return result
    try:
        source_files = _list_storage_files(storage, source_prefix)
    except CubeWorkspaceError as exc:
        result.failed += 1
        result.errors.append(str(exc))
        return result
    if not source_files:
        return result

    for agent, target_prefix in normalized_targets.items():
        try:
            existing = {key for key, _ in _list_storage_files(storage, target_prefix)}
        except CubeWorkspaceError as exc:
            result.failed += 1
            result.errors.append(f"{agent}: {exc}")
            continue
        missing: list[tuple[str, str, str]] = []
        for source_key, relative in source_files:
            target_key = posixpath.join(target_prefix, relative)
            if target_key in existing:
                result.skipped += 1
            else:
                missing.append((source_key, relative, target_key))
        if dry_run:
            result.planned += len(missing)
            continue
        _copy_missing_files(storage, agent, missing, batch_size=batch_size, result=result)
    return result


def _list_sandbox_legacy_files(sandbox: Any, base: str) -> list[str]:
    excluded = (posixpath.join(base, "agents"), posixpath.join(base, ".octop"))
    command = (
        f"find {shlex.quote(base)} -mindepth 1 "
        f"\\( -path {shlex.quote(excluded[0])} -o -path {shlex.quote(excluded[1])} \\) -prune "
        "-o -type f -print"
    )
    result = _run_raw(sandbox, command)
    if result.exit_code != 0:
        raise CubeWorkspaceError(f"cannot list legacy workspace {base}: {result.output.strip()}")
    prefix = base.rstrip("/") + "/"
    relative: list[str] = []
    for line in result.output.splitlines():
        path = line.strip()
        if path.startswith(prefix) and len(path) > len(prefix):
            relative.append(path[len(prefix) :])
    return sorted(set(relative))


def migrate_sandbox_files(
    sandbox: Any,
    *,
    base_path: str,
    agents: Sequence[str],
    dry_run: bool = False,
) -> MigrationResult:
    """Copy legacy files inside a live shared sandbox to per-agent roots.

    Used for deployments without object-storage backups.  Files marked under
    ``agents/`` and ``.octop/`` are excluded, and existing target files are
    never overwritten.
    """
    result = MigrationResult()
    base = normalize_workspace_base(base_path)
    try:
        validated_agents = [validate_path_segment(agent, "octop_agent") for agent in agents]
    except ValueError as exc:
        result.failed += 1
        result.errors.append(str(exc))
        return result
    try:
        relatives = _list_sandbox_legacy_files(sandbox, base)
    except CubeWorkspaceError as exc:
        result.failed += 1
        result.errors.append(str(exc))
        return result

    for relative in relatives:
        source = posixpath.join(base, relative)
        for agent in validated_agents:
            dest = posixpath.join(base, "agents", agent, relative)
            qsource = shlex.quote(source)
            qdest = shlex.quote(dest)
            if dry_run:
                probe = _run_raw(sandbox, f"test -e {qdest}")
                if probe.exit_code == 0:
                    result.skipped += 1
                else:
                    result.planned += 1
                continue
            parent = shlex.quote(posixpath.dirname(dest))
            command = (
                f"if [ -e {qdest} ]; then echo SKIP; "
                f"else mkdir -p -- {parent} && cp -a -- {qsource} {qdest} && echo COPIED; fi"
            )
            response = _run_raw(sandbox, command)
            output = response.output.strip()
            if response.exit_code == 0 and output == "COPIED":
                result.copied += 1
            elif response.exit_code == 0 and output == "SKIP":
                result.skipped += 1
            else:
                result.failed += 1
                detail = output or response.output.strip() or f"exit {response.exit_code}"
                result.errors.append(f"cannot copy {source} to {dest}: {detail}")
    return result


def _merge_result(total: MigrationResult, part: MigrationResult) -> None:
    total.copied += part.copied
    total.planned += part.planned
    total.skipped += part.skipped
    total.failed += part.failed
    total.errors.extend(part.errors)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m octop_harness.backends.cube_migrate",
        description="Copy legacy CubeSandbox user-scope workspace data into per-agent layouts.",
    )
    parser.add_argument("--user", required=True, help="Octop owner id (octop_user)")
    parser.add_argument("--agent", action="append", required=True, help="Target agent id; repeatable")
    parser.add_argument(
        "--backup-spec",
        default=os.environ.get("OCTOP_CUBE_WORKSPACE_BACKUP", "").strip() or None,
        help="Object-storage backend spec JSON (defaults to OCTOP_CUBE_WORKSPACE_BACKUP)",
    )
    parser.add_argument(
        "--from-prefix",
        default=None,
        help="Legacy shared prefix (default: /cube-workspaces/<user>/_shared)",
    )
    parser.add_argument(
        "--prefix-base",
        default=DEFAULT_WORKSPACE_PREFIX,
        help="New backup namespace root (default: /cube-workspaces)",
    )
    parser.add_argument(
        "--base-path",
        default=os.environ.get("OCTOP_CUBE_WORKSPACE_BACKUP_PATH", "").strip() or DEFAULT_WORKSPACE_BASE,
        help="Legacy workspace base directory inside the sandbox (default: /workspace)",
    )
    parser.add_argument(
        "--sandbox-copy",
        action="store_true",
        help="Also copy legacy files inside a live shared sandbox (for deployments without backups)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Object-storage batch size (default: 32)")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform copies; without this flag the command only reports a dry-run plan",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    dry_run = not args.apply
    total = MigrationResult()
    ran = False

    if args.backup_spec:
        ran = True
        try:
            spec = json.loads(args.backup_spec)
            if not isinstance(spec, dict) or "type" not in spec:
                raise ValueError("backup spec must be a JSON object with a 'type' key")
            from octop_harness.backends import resolve_backend

            storage = resolve_backend(spec, _scope_host_artifacts=False)
            targets = {
                agent: default_workspace_prefix(
                    args.user,
                    agent,
                    "user",
                    base_prefix=args.prefix_base,
                )
                for agent in args.agent
            }
            legacy_prefix = args.from_prefix or f"/cube-workspaces/{args.user}/_shared"
            _merge_result(
                total,
                migrate_backup_prefixes(
                    storage,
                    legacy_prefix=legacy_prefix,
                    targets=targets,
                    dry_run=dry_run,
                    batch_size=args.batch_size,
                ),
            )
        except Exception as exc:  # CLI reports config/runtime errors as JSON
            total.failed += 1
            total.errors.append(str(exc))

    if args.sandbox_copy:
        ran = True
        sandbox = None
        try:
            from octop_harness.backends.cube_sandbox import CubeSandbox

            sandbox = CubeSandbox(
                octop_user=args.user,
                octop_agent=args.agent[0],
                octop_scope="user",
                workspace_base=args.base_path,
                reuse_only=True,
            )
            _merge_result(
                total,
                migrate_sandbox_files(
                    sandbox,
                    base_path=args.base_path,
                    agents=args.agent,
                    dry_run=dry_run,
                ),
            )
        except Exception as exc:
            total.failed += 1
            total.errors.append(str(exc))
        finally:
            if sandbox is not None:
                sandbox.close()

    if not ran:
        parser.error("nothing to migrate: pass --backup-spec/OCTOP_CUBE_WORKSPACE_BACKUP or --sandbox-copy")

    payload = {"ok": total.ok, "dry_run": dry_run, **dataclasses.asdict(total)}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if total.ok else 1


if __name__ == "__main__":
    sys.exit(run())
