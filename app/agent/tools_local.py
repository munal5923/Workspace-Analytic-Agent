"""Local file discovery, opaque file_id registry, copy-to-staging, and SHA-256 hashing.

Security invariants:
- Only files inside configured allowlisted directories are ever discovered or staged.
- Symlinks escaping allowlisted roots are rejected via ``validate_allowed_path``.
- Clients and LLMs only receive opaque ``file_id`` values, never raw OS paths.
- ``stage_inputs`` copies source files into an isolated per-run staging directory
  while hashing the exact copied bytes (avoiding TOCTOU) and marks staged copies
  read-only so generated ``transform.py`` scripts never see original source folders.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import openpyxl
import xlrd

from app.agent.models import FileMetadata, StagedInput
from app.security import PathNotAllowedError, validate_allowed_path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".csv", ".xlsx", ".xls"})
_HASH_CHUNK_BYTES = 65_536

_QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "file",
        "files",
        "sheet",
        "sheets",
        "excel",
        "csv",
        "xlsx",
        "xls",
        "merge",
        "join",
        "clean",
        "find",
        "load",
        "open",
        "downloads",
        "folder",
        "please",
        "using",
        "table",
        "data",
    }
)


def _is_ignored_filename(name: str) -> bool:
    """Skip Office lock files, dotfiles, and temporary files."""
    if not name or name.startswith(".") or name.startswith("~$"):
        return True
    if name.lower().endswith((".tmp", ".bak", ".crdownload", ".part")):
        return True
    return False


def compute_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in 64 KB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_and_hash(src: Path, dst: Path) -> tuple[str, int]:
    """Copy ``src`` to ``dst`` while hashing the exact bytes transferred."""
    digest = hashlib.sha256()
    total_bytes = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as reader, dst.open("wb") as writer:
        while True:
            chunk = reader.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            writer.write(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


def _mark_read_only(path: Path) -> None:
    """Apply read-only permissions to a staged copy (best-effort across OSes)."""
    try:
        if os.name == "posix":
            os.chmod(path, 0o444)
        else:
            os.chmod(path, stat.S_IREAD)
    except OSError as exc:
        logger.debug("Could not mark staged copy read-only (%s): %s", path, exc)


def inspect_sheet_names(path: Path) -> list[str]:
    """Inspect sheet names without loading full workbook cell contents."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return ["CSV"]
    if ext == ".xlsx":
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            return list(wb.sheetnames)
        finally:
            wb.close()
    if ext == ".xls":
        wb = xlrd.open_workbook(filename=str(path), on_demand=True)
        try:
            return list(wb.sheet_names())
        finally:
            wb.release_resources()
    return []


def _iter_candidate_files(root: Path, max_depth: int) -> list[Path]:
    """Walk ``root`` up to ``max_depth`` levels without following symlinked dirs."""
    discovered: list[Path] = []
    if not root.exists() or not root.is_dir():
        return discovered

    def _walk(current: Path, depth: int) -> None:
        try:
            entries = list(os.scandir(current))
        except OSError as exc:
            logger.warning("Cannot scan directory %s: %s", current, exc)
            return

        for entry in entries:
            if _is_ignored_filename(entry.name):
                continue
            entry_path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < max_depth:
                        _walk(entry_path, depth + 1)
                elif entry.is_file(follow_symlinks=True):
                    if entry_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                        discovered.append(entry_path)
            except OSError:
                continue

    _walk(root, 0)
    return discovered


class FileRegistry:
    """Server-side registry mapping opaque ``file_id`` tokens to allowlisted files."""

    def __init__(
        self,
        allowed_dirs: Sequence[str | Path],
        *,
        max_depth: int = 2,
        id_salt: bytes | None = None,
    ) -> None:
        self._allowed_dirs: list[Path] = [
            Path(d).expanduser().resolve() for d in allowed_dirs if str(d).strip()
        ]
        self._max_depth = max(0, int(max_depth))
        self._id_salt = id_salt if id_salt is not None else secrets.token_bytes(32)
        self._id_to_path: dict[str, Path] = {}
        self._id_to_meta: dict[str, FileMetadata] = {}

    @property
    def allowed_dirs(self) -> list[Path]:
        return list(self._allowed_dirs)

    def _make_file_id(self, resolved_path: Path) -> str:
        digest = hmac.new(
            self._id_salt, str(resolved_path).encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return f"f_{digest[:12]}"

    def refresh(
        self, allowed_dirs: Sequence[str | Path] | None = None
    ) -> list[FileMetadata]:
        """Rescan allowlisted directories and rebuild the file metadata index."""
        if allowed_dirs is not None:
            self._allowed_dirs = [
                Path(d).expanduser().resolve() for d in allowed_dirs if str(d).strip()
            ]

        new_id_to_path: dict[str, Path] = {}
        new_id_to_meta: dict[str, FileMetadata] = {}
        seen_resolved: set[Path] = set()

        for root in self._allowed_dirs:
            folder_label = root.name or str(root)
            for candidate in _iter_candidate_files(root, self._max_depth):
                try:
                    resolved = validate_allowed_path(
                        candidate,
                        self._allowed_dirs,
                        must_exist=True,
                        allow_directory=False,
                    )
                except PathNotAllowedError:
                    # Silently skip symlinks escaping allowlisted roots.
                    continue

                if resolved in seen_resolved:
                    continue
                seen_resolved.add(resolved)

                try:
                    stat_info = resolved.stat()
                except OSError:
                    continue

                try:
                    sheets = inspect_sheet_names(resolved)
                except Exception as exc:
                    logger.warning(
                        "Skipping unreadable workbook %s: %s", resolved.name, exc
                    )
                    continue

                file_id = self._make_file_id(resolved)
                modified_utc = datetime.fromtimestamp(
                    stat_info.st_mtime, tz=timezone.utc
                ).isoformat()

                rel_label = folder_label
                try:
                    rel_parent = resolved.parent.relative_to(root)
                    if str(rel_parent) != ".":
                        rel_label = f"{folder_label}/{rel_parent.as_posix()}"
                except ValueError:
                    pass

                meta = FileMetadata(
                    file_id=file_id,
                    filename=resolved.name,
                    folder_label=rel_label,
                    extension=resolved.suffix.lower(),
                    size_bytes=stat_info.st_size,
                    modified_at_utc=modified_utc,
                    sheet_names=sheets,
                    source_type="local",
                )
                new_id_to_path[file_id] = resolved
                new_id_to_meta[file_id] = meta

        self._id_to_path = new_id_to_path
        self._id_to_meta = new_id_to_meta
        return self.list_files()

    def list_files(self) -> list[FileMetadata]:
        """Return discovered files ordered newest-first."""
        return sorted(
            self._id_to_meta.values(),
            key=lambda m: (m.modified_at_utc, m.filename.lower()),
            reverse=True,
        )

    def get_metadata(self, file_id: str) -> FileMetadata:
        """Return metadata for an opaque ``file_id`` or raise ``KeyError``."""
        if file_id not in self._id_to_meta:
            raise KeyError(f"Unknown file_id: {file_id}")
        return self._id_to_meta[file_id]

    def resolve_file_path(self, file_id: str) -> Path:
        """Resolve an opaque ``file_id`` and re-verify allowlist membership."""
        if file_id not in self._id_to_path:
            raise KeyError(f"Unknown file_id: {file_id}")
        candidate = self._id_to_path[file_id]
        return validate_allowed_path(
            candidate,
            self._allowed_dirs,
            must_exist=True,
            allow_directory=False,
        )

    def find_explicitly_mentioned_files(self, prompt: str) -> list[FileMetadata]:
        """Return discovered files explicitly named (filename or stem) in ``prompt``.

        Used for hybrid selection: when a user ticks files in the sidebar AND
        also names another file in chat (e.g. ``"SCM Staging Area - Hefa list.csv"``),
        only explicitly referenced files are added—never unrelated fuzzy guesses.
        """
        norm_prompt = re.sub(r"\s+", " ", prompt.strip().lower())
        if not norm_prompt:
            return []

        quoted_phrases = [
            re.sub(r"\s+", " ", q.strip().lower())
            for q in re.findall(r'["\']([^"\']{3,200})["\']', prompt)
            if q.strip()
        ]

        matched: list[FileMetadata] = []
        for meta in self.list_files():
            norm_name = re.sub(r"\s+", " ", meta.filename.strip().lower())
            norm_stem = re.sub(r"\s+", " ", Path(meta.filename).stem.strip().lower())

            if norm_name in norm_prompt:
                matched.append(meta)
                continue

            if any(q == norm_name or q == norm_stem for q in quoted_phrases):
                matched.append(meta)
                continue

            if len(norm_stem) >= 4:
                pattern = r"(?<![a-z0-9])" + re.escape(norm_stem) + r"(?![a-z0-9])"
                if re.search(pattern, norm_prompt):
                    matched.append(meta)

        return matched

    def find_matching_files(self, query: str, limit: int = 10) -> list[FileMetadata]:
        """Rank discovered files matching a natural-language query."""
        explicit = self.find_explicitly_mentioned_files(query)
        if explicit:
            return explicit[:limit]

        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", query.lower())
            if len(tok) >= 2 and tok not in _QUERY_STOPWORDS
        ]
        if not tokens:
            return self.list_files()[:limit]

        scored: list[tuple[int, str, FileMetadata]] = []
        for meta in self._id_to_meta.values():
            stem_lower = Path(meta.filename).stem.lower()
            haystack = " ".join(
                [stem_lower, meta.folder_label.lower(), *(s.lower() for s in meta.sheet_names)]
            )
            score = 0
            for tok in tokens:
                if tok in stem_lower:
                    score += 3
                elif tok in haystack:
                    score += 1
            if score > 0:
                scored.append((score, meta.modified_at_utc, meta))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def stage_inputs(
        self,
        file_ids: Sequence[str],
        staging_dir: Path,
        *,
        sheet_overrides: dict[str, str] | None = None,
    ) -> list[StagedInput]:
        """Copy selected files into ``<staging_dir>/inputs/`` and hash during copy.

        Returns immutable ``StagedInput`` descriptors. Generated scripts only
        receive ``staged_path`` and never the original folder paths.
        """
        if not file_ids:
            raise ValueError("At least one file_id must be provided for staging.")

        inputs_dir = (staging_dir / "inputs").resolve()
        inputs_dir.mkdir(parents=True, exist_ok=True)
        overrides = sheet_overrides or {}

        staged_records: list[StagedInput] = []
        seen_ids: set[str] = set()

        for file_id in file_ids:
            if file_id in seen_ids:
                continue
            seen_ids.add(file_id)

            original_path = self.resolve_file_path(file_id)
            meta = self.get_metadata(file_id)
            ext = original_path.suffix.lower()
            staged_path = (inputs_dir / f"{file_id}{ext}").resolve()

            # Ensure previous read-only staged copy can be replaced if re-staging same dir.
            if staged_path.exists():
                try:
                    os.chmod(staged_path, 0o600 if os.name == "posix" else stat.S_IWRITE)
                except OSError:
                    pass

            sha256_hex, copied_bytes = _copy_and_hash(original_path, staged_path)
            _mark_read_only(staged_path)

            stat_info = original_path.stat()
            modified_utc = datetime.fromtimestamp(
                stat_info.st_mtime, tz=timezone.utc
            ).isoformat()

            chosen_sheet = overrides.get(file_id)
            if chosen_sheet is None:
                chosen_sheet = meta.sheet_names[0] if meta.sheet_names else "Sheet1"
            elif meta.sheet_names and chosen_sheet not in meta.sheet_names:
                raise ValueError(
                    f"Sheet '{chosen_sheet}' not found in '{meta.filename}'. "
                    f"Available sheets: {meta.sheet_names}"
                )

            staged_records.append(
                StagedInput(
                    file_id=file_id,
                    filename=meta.filename,
                    original_path=str(original_path),
                    staged_path=str(staged_path),
                    extension=ext,
                    sheet_name=chosen_sheet,
                    modified_at_utc=modified_utc,
                    sha256=sha256_hex,
                    size_bytes=copied_bytes,
                    source_type=meta.source_type,
                )
            )

        return staged_records


def verify_staged_inputs_unchanged(staged_inputs: Sequence[StagedInput]) -> list[str]:
    """Re-hash original files and return mismatch descriptions (empty = all intact)."""
    drifts: list[str] = []
    for item in staged_inputs:
        original = Path(item.original_path)
        if not original.exists():
            drifts.append(
                f"Source file '{item.filename}' ({item.file_id}) no longer exists."
            )
            continue
        current_hash = compute_sha256(original)
        if current_hash != item.sha256:
            drifts.append(
                f"Source file '{item.filename}' ({item.file_id}) changed since preview "
                f"(expected {item.sha256[:12]}..., got {current_hash[:12]}...)."
            )
    return drifts

