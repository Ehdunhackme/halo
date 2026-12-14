# ruff: noqa: T201
"""Sanitize, secret-scan, and archive coding-agent trajectories for Halo Competition submission.

Reads one or more JSONL/JSON/Markdown session logs, strips/redacts any secret-looking patterns
(HF tokens, OpenAI/Anthropic/GitHub keys, Bearer tokens, cookies, emails, absolute home dirs),
verifies zero residual matches, and writes a compact `.tar.gz` archive under 10 MB.

Usage:
    python competition/libero/export_trajectories.py \\
        --input /path/to/transcript.jsonl \\
        --out competition/libero/trajectories_randy.tar.gz \\
        --max-mb 9.5
"""

from __future__ import annotations

import argparse
import io
import re
import tarfile
from pathlib import Path

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("modal_token", re.compile(r"\bak-[A-Za-z0-9]{16,}\b|\bas-[A-Za-z0-9]{16,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}\b")),
    ("bearer_header", re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{20,}")),
    ("cookie_header", re.compile(r"(?i)((?:Cookie|Set-Cookie|Authorization)\s*[:=]\s*)[^\r\n\"']{16,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
]

HOME_DIR_RE = re.compile(r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def sanitize_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact credentials, home paths, and personal emails; return sanitized text and redaction counts."""
    counts: dict[str, int] = {}
    out = text
    for name, pat in SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED_{name.upper()}]", out)
        if n:
            counts[name] = counts.get(name, 0) + n
    out, n_home = HOME_DIR_RE.subn("/HOME", out)
    if n_home:
        counts["home_path"] = n_home
    out, n_email = EMAIL_RE.subn("[REDACTED_EMAIL]", out)
    if n_email:
        counts["email"] = n_email
    return out, counts


def verify_clean(text: str) -> list[str]:
    """Return list of secret pattern names still matching TEXT (must be empty)."""
    hits = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


def package_trajectories(inputs: list[Path], out_tar_gz: Path, max_mb: float = 9.5) -> dict[str, object]:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    total_counts: dict[str, int] = {}
    archived_files: list[str] = []

    with tarfile.open(out_tar_gz, "w:gz") as tf:
        for idx, path in enumerate(inputs):
            raw = path.read_text(encoding="utf-8", errors="replace")
            clean, counts = sanitize_text(raw)
            residual = verify_clean(clean)
            if residual:
                raise RuntimeError(f"Residual secret pattern(s) after sanitization in {path}: {residual}")
            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + v
            arcname = f"trajectories/{idx:02d}_{path.name}"
            payload = clean.encode("utf-8")
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
            archived_files.append(arcname)

    size_mb = out_tar_gz.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise RuntimeError(f"Archive {out_tar_gz} is {size_mb:.2f} MiB, exceeding limit {max_mb:.2f} MiB")
    return {
        "archive": str(out_tar_gz),
        "size_mb": round(size_mb, 3),
        "files": archived_files,
        "redactions": total_counts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, action="append", required=True, help="Session log file to sanitize & pack.")
    p.add_argument("--out", type=Path, required=True, help="Output .tar.gz path.")
    p.add_argument("--max-mb", type=float, default=9.5, help="Hard size ceiling in MiB (default: 9.5).")
    args = p.parse_args()
    summary = package_trajectories(args.input, args.out, max_mb=args.max_mb)
    print(f"Packaged {len(summary['files'])} trajectory file(s) -> {summary['archive']} ({summary['size_mb']} MiB)")
    print(f"Redactions applied: {summary['redactions']}")


if __name__ == "__main__":
    main()
