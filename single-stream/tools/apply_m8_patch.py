#!/usr/bin/env python3
"""Apply the archived m<=8 patch after full two-file hash preflight.

Standard library only. No b12x/torch/vLLM import and no GPU initialization.
Use an explicitly selected independent virtual environment; historical shared
server environments are rejected even if accessed through a symlink.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

PATCHES = (
    {
        "path": "b12x/moe/_shared/kernels/tiny_decode.py",
        "before": "39893d9c8241136cd92a197358d721448e0a12846cb6c72327c5e663b96df3db",
        "after": "d0c67d706e02a5624df3ce7d58abb8d0c6e60ff40ac3acdf84cb12e4fc79e6ea",
        "replacements": (
            (b"if m < 1 or m > 4:", b"if m < 1 or m > 8:"),
            (b"tiny_decode supports 1 <= m <= 4", b"tiny_decode supports 1 <= m <= 8"),
        ),
    },
    {
        "path": "b12x/moe/fused_moe/_impl.py",
        "before": "fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e",
        "after": "dfaa551a00443a3a94dacc3ca6052c48ea718ac50551a1c339c38feb9c579b78",
        "replacements": ((b"1 <= num_tokens <= 4", b"1 <= num_tokens <= 8"),),
    },
)
FORBIDDEN_ROOTS = (
    Path("/home/zoujiarui/aiinfra/.venv"),
    Path("/home/zoujiarui/aiinfra/task3/runtime/venvs"),
    Path("/home/zoujiarui/aiinfra/task4/runtime/venvs"),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reject_historical(path: Path) -> None:
    """Check lexical and canonical forms, including a symlink into old venvs."""
    for candidate in (path.absolute(), path.resolve()):
        for forbidden in FORBIDDEN_ROOTS:
            if candidate == forbidden or forbidden in candidate.parents:
                raise ValueError(f"refusing shared historical server environment: {candidate}")


def find_venv(site: Path) -> Path:
    for parent in (site, *site.parents):
        if (parent / "pyvenv.cfg").is_file():
            reject_historical(parent)
            return parent
    raise ValueError("target must belong to an independent venv with pyvenv.cfg")


def resolve_site(*, site_packages: str | None, python: str | None) -> tuple[Path, Path]:
    if site_packages is not None:
        proposed = Path(site_packages).expanduser().absolute()
        reject_historical(proposed)
        site = proposed.resolve(strict=True)
        if not site.is_dir() or site.name != "site-packages":
            raise ValueError("--site-packages must point to an existing site-packages directory")
        venv = find_venv(site)
    else:
        # Preserve the venv's lexical bin/python path; resolving its usual
        # symlink first would incorrectly identify the base interpreter.
        executable = Path(python or "").expanduser().absolute()
        reject_historical(executable)
        if not executable.is_file():
            raise ValueError(f"Python executable does not exist: {executable}")
        venv = executable.parent.parent
        if executable.parent.name not in ("bin", "Scripts") or not (venv / "pyvenv.cfg").is_file():
            raise ValueError("--python must explicitly name bin/python in an independent venv")
        reject_historical(venv)
        probe = (
            "import json,sys,sysconfig; "
            "r=sys.argv[1]; "
            "p=sysconfig.get_paths(vars={'base':r,'platbase':r}); "
            "print(json.dumps({'purelib':p['purelib'],'platlib':p['platlib'],"
            "'implementation':sys.implementation.name,'version':list(sys.version_info[:3])}))"
        )
        # -I ignores PYTHONPATH/user site; -S skips sitecustomize entirely.
        # Explicitly remove startup injection variables as a second guard.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
        result = subprocess.run(
            [str(executable), "-I", "-S", "-c", probe, str(venv.absolute())],
            check=True, capture_output=True, text=True, env=env, timeout=30,
        )
        metadata = json.loads(result.stdout)
        candidates = {Path(metadata[k]).resolve() for k in ("purelib", "platlib")}
        candidates = {p for p in candidates if p.is_dir() and (p / "b12x").is_dir()}
        if len(candidates) != 1:
            raise ValueError(f"expected one installed b12x site-packages, found {len(candidates)}")
        site = candidates.pop()
        venv = venv.resolve()
        if venv not in site.parents:
            raise ValueError("interpreter resolved site-packages outside the selected venv")
    reject_historical(site)
    return site, venv.resolve()


def preflight(site: Path) -> list[dict]:
    """Read and validate both files before any temporary or target file write."""
    prepared = []
    for patch in PATCHES:
        path = site / patch["path"]
        if path.is_symlink():
            raise ValueError(f"refusing symlinked dependency source: {path}")
        resolved = path.resolve(strict=True)
        if site not in resolved.parents or not resolved.is_file():
            raise ValueError(f"dependency source is outside selected site-packages: {path}")
        original = resolved.read_bytes()
        observed = sha256(original)
        if observed == patch["after"]:
            state, changed = "already_patched", original
        elif observed == patch["before"]:
            changed = original
            for before, after in patch["replacements"]:
                if changed.count(before) != 1:
                    raise ValueError(f"replacement is not unique: {patch['path']}")
                changed = changed.replace(before, after)
            if sha256(changed) != patch["after"]:
                raise ValueError(f"patched hash mismatch: {patch['path']}")
            state = "ready_to_patch"
        else:
            raise ValueError(f"source mismatch: {patch['path']} observed SHA256={observed}")
        prepared.append({"path": resolved, "relative": patch["path"], "original": original,
                         "patched": changed, "state": state, "before_sha256": observed,
                         "after_sha256": patch["after"]})
    return prepared


def atomic_replace(path: Path, data: bytes, mode: int) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".m8-patch-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def apply(prepared: list[dict]) -> None:
    # Recheck the complete transaction before the first write to detect drift
    # since preflight. This is not a lock against another concurrent patcher.
    for item in prepared:
        if item["path"].read_bytes() != item["original"]:
            raise ValueError(f"source changed after preflight: {item['relative']}")
    written = []
    try:
        for item in prepared:
            if item["state"] == "already_patched":
                continue
            mode = stat.S_IMODE(item["path"].stat().st_mode)
            atomic_replace(item["path"], item["patched"], mode)
            written.append((item, mode))
            if sha256(item["path"].read_bytes()) != item["after_sha256"]:
                raise ValueError(f"post-write hash mismatch: {item['relative']}")
    except BaseException:
        for item, mode in reversed(written):
            atomic_replace(item["path"], item["original"], mode)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--site-packages", help="explicit site-packages in a new independent venv")
    target.add_argument("--python", help="explicit new venv's bin/python; metadata probe uses -I -S")
    parser.add_argument("--check", action="store_true", help="preflight only; do not write")
    args = parser.parse_args(argv)
    try:
        site, venv = resolve_site(site_packages=args.site_packages, python=args.python)
        prepared = preflight(site)
        if not args.check:
            apply(prepared)
        report = {
            "mode": "check" if args.check else "apply", "site_packages": str(site),
            "venv": str(venv), "torch_imported": False, "GPU_initialized": False,
            "files": [{k: str(v) if isinstance(v, Path) else v for k, v in item.items()
                       if k not in ("original", "patched")} for item in prepared],
        }
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"m8 patch stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
