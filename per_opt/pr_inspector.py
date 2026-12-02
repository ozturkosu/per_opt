"""GitHub PR inspection, build-target auto-discovery, worktree checkout, and CMake build."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PR_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>\d+)(?:/.*)?$"
)


def parse_pr_url(url: str) -> Tuple[str, str, int]:
    m = PR_URL_RE.match(url.strip())
    if not m:
        raise ValueError(
            f"Invalid GitHub PR URL: {url!r}. Expected https://github.com/<owner>/<repo>/pull/<number>"
        )
    return m.group("owner"), m.group("repo"), int(m.group("number"))


def fetch_pr_metadata(pr_url: str) -> Dict[str, Any]:
    """Fetch PR metadata + changed files via `gh pr view` (fallback to GitHub REST API)."""
    owner, repo, number = parse_pr_url(pr_url)

    if shutil.which("gh"):
        cmd = [
            "gh",
            "pr",
            "view",
            str(number),
            "--repo",
            f"{owner}/{repo}",
            "--json",
            "number,title,body,headRefName,headRefOid,baseRefName,state,files,url,author",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            data["owner"] = owner
            data["repo"] = repo
            return data

    # Fallback: GitHub public REST API via curl/urllib
    import urllib.request

    def _get_json(api_url: str) -> Any:
        req = urllib.request.Request(
            api_url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "per_opt/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    pr = _get_json(f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}")
    files = _get_json(f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}/files?per_page=100")
    return {
        "owner": owner,
        "repo": repo,
        "number": pr["number"],
        "title": pr.get("title", ""),
        "body": pr.get("body") or "",
        "headRefName": pr.get("head", {}).get("ref", ""),
        "headRefOid": pr.get("head", {}).get("sha", ""),
        "baseRefName": pr.get("base", {}).get("ref", ""),
        "state": pr.get("state", ""),
        "url": pr.get("html_url", pr_url),
        "author": {"login": pr.get("user", {}).get("login", "")},
        "files": [
            {
                "path": f["filename"],
                "additions": f.get("additions", 0),
                "deletions": f.get("deletions", 0),
                "changeType": f.get("status", "").upper(),
            }
            for f in files
        ],
    }


def discover_targets_and_run_plan(
    pr_meta: Dict[str, Any],
    worktree_dir: Optional[Path] = None,
    target_override: Optional[str] = None,
    run_args_override: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Infer project root, CMake target, run flags, and GPU arch hints from PR files & body."""
    body = pr_meta.get("body") or ""
    files = [f.get("path", "") for f in pr_meta.get("files", [])]

    # 1. Detect subproject inside rocm-libraries monorepo
    subproject = "."
    for f in files:
        if f.startswith("projects/composablekernel/"):
            subproject = "projects/composablekernel"
            break
        m = re.match(r"^(projects/[^/]+)/", f)
        if m:
            subproject = m.group(1)
            break

    # 2. Extract explicit build/run snippets from PR body
    body_targets = re.findall(r"cmake\s+--build\s+\S+\s+--target\s+([A-Za-z0-9_.-]+)", body)
    body_runs = re.findall(r"\./bin/([A-Za-z0-9_.-]+)([^\n#]*)", body)

    # 3. Scan modified CMakeLists.txt in worktree (if available) for added executables
    cmake_targets: List[str] = []
    if worktree_dir is not None:
        for f in files:
            if f.endswith("CMakeLists.txt"):
                p = worktree_dir / f
                if p.exists():
                    txt = p.read_text(errors="replace")
                    for m in re.finditer(
                        r"add_executable\s*\(\s*([A-Za-z0-9_.-]+)\s+([^)]+)\)", txt
                    ):
                        tname, srcs = m.group(1), m.group(2)
                        # Prefer targets whose source files were touched by this PR
                        src_tokens = srcs.split()
                        if any(
                            any(f2.endswith("/" + st) or f2 == st for f2 in files)
                            for st in src_tokens
                        ):
                            if tname not in cmake_targets:
                                cmake_targets.append(tname)

    # Choose best target: explicit override > body --target > example in cmake_targets > body ./bin/ > first cmake_target
    candidate_targets: List[str] = []
    for t in body_targets + [r[0] for r in body_runs] + cmake_targets:
        if t and t not in candidate_targets:
            candidate_targets.append(t)

    if target_override:
        chosen_target = target_override
    else:
        # Prefer example/benchmark executables over unit tests
        example_first = [t for t in candidate_targets if "example" in t or "bench" in t]
        chosen_target = example_first[0] if example_first else (candidate_targets[0] if candidate_targets else "")

    # Infer run arguments (prefer the longest / --benchmark invocation matching chosen_target)
    if run_args_override is not None:
        chosen_args = list(run_args_override)
    else:
        chosen_args = []
        matching_runs = [r[1].strip() for r in body_runs if r[0] == chosen_target]
        bench_runs = [a for a in matching_runs if "--benchmark" in a or "-b" in a]
        if bench_runs:
            chosen_args = bench_runs[0].split()
        elif matching_runs:
            # Pick non-empty args if any
            non_empty = [a for a in matching_runs if a]
            if non_empty:
                chosen_args = non_empty[0].split()

    # Detect GPU arch hints
    arch_hints: List[str] = []
    for arch in ("gfx950", "gfx942", "gfx90a", "gfx1250", "gfx1201", "gfx1100"):
        if arch in body or any(arch in f for f in files):
            arch_hints.append(arch)

    # Categorize changed source files (kernel headers & drivers)
    kernel_files = [
        f for f in files if f.endswith((".hpp", ".h", ".cpp", ".cu", ".hip")) and not f.startswith("test/")
    ]

    return {
        "subproject": subproject,
        "target": chosen_target,
        "candidate_targets": candidate_targets,
        "run_args": chosen_args,
        "arch_hints": arch_hints,
        "kernel_files": kernel_files,
        "all_files": files,
    }


def find_reference_repo(owner: str, repo: str) -> Optional[Path]:
    """Locate an existing local clone of owner/repo to avoid full re-cloning."""
    home = Path.home()
    candidates = [
        home / "CK" / repo,
        home / repo,
        home / f"{repo}-pr",
        Path("/home/AMD") / os.environ.get("USER", "muozturk") / "CK" / repo,
    ]
    for c in candidates:
        if (c / ".git").exists():
            return c
    return None


def ensure_worktree(
    pr_meta: Dict[str, Any],
    cache_root: Path,
    progress_cb=None,
) -> Path:
    """Fetch PR head into a cached repo and check out an isolated worktree at exact head SHA."""
    owner = pr_meta["owner"]
    repo = pr_meta["repo"]
    number = pr_meta["number"]
    head_sha = pr_meta.get("headRefOid", "")

    wt_dir = cache_root / "worktrees" / f"pr_{number}"
    ref_repo = find_reference_repo(owner, repo)

    if ref_repo is None:
        ref_repo = cache_root / "repos" / f"{owner}_{repo}"
        if not (ref_repo / ".git").exists():
            ref_repo.parent.mkdir(parents=True, exist_ok=True)
            if progress_cb:
                progress_cb(f"Cloning {owner}/{repo} (blobless) into {ref_repo}...")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--filter=blob:none",
                    "--no-checkout",
                    f"https://github.com/{owner}/{repo}.git",
                    str(ref_repo),
                ],
                check=True,
            )

    # Check if worktree already exists at the exact head SHA
    if wt_dir.exists() and (wt_dir / ".git").exists() and head_sha:
        cur = subprocess.run(
            ["git", "-C", str(wt_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if cur.returncode == 0 and cur.stdout.strip() == head_sha:
            if progress_cb:
                progress_cb(f"Reusing cached worktree at {wt_dir} ({head_sha[:10]})")
            return wt_dir

    pr_ref = f"refs/remotes/origin/pr/{number}"
    if progress_cb:
        progress_cb(f"Fetching PR #{number} head into {ref_repo}...")
    subprocess.run(
        ["git", "-C", str(ref_repo), "fetch", "origin", f"pull/{number}/head:{pr_ref}", "--force"],
        check=True,
    )

    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    if not wt_dir.exists():
        if progress_cb:
            progress_cb(f"Creating isolated worktree at {wt_dir}...")
        subprocess.run(
            ["git", "-C", str(ref_repo), "worktree", "add", "--detach", str(wt_dir), pr_ref],
            check=True,
        )
    else:
        if progress_cb:
            progress_cb(f"Updating worktree {wt_dir} to {pr_ref}...")
        subprocess.run(
            ["git", "-C", str(wt_dir), "checkout", "--detach", pr_ref],
            check=True,
        )
    return wt_dir


def build_target(
    worktree_dir: Path,
    subproject: str,
    target: str,
    gpu_arch: str,
    cache_root: Path,
    pr_number: int,
    jobs: int = 16,
    force_rebuild: bool = False,
    progress_cb=None,
) -> Path:
    """Configure (if needed) and build the target executable with CMake + Ninja."""
    src_dir = (worktree_dir / subproject).resolve()
    bld_dir = cache_root / "builds" / f"pr_{pr_number}_{gpu_arch}"
    bin_path = bld_dir / "bin" / target

    if bin_path.exists() and not force_rebuild:
        # Verify binary is newer than worktree HEAD commit time or run quick ninja incremental build
        if progress_cb:
            progress_cb(f"Checking incremental build for {target} in {bld_dir}...")
        inc = subprocess.run(
            ["cmake", "--build", str(bld_dir), "--target", target, "-j", str(jobs)],
            capture_output=True,
            text=True,
        )
        if inc.returncode == 0 and bin_path.exists():
            return bin_path

    bld_dir.mkdir(parents=True, exist_ok=True)

    # Pick ROCm compiler
    rocm_clang = Path("/opt/rocm/llvm/bin/clang++")
    amdclang = Path("/opt/rocm/bin/amdclang++")
    cxx = str(rocm_clang) if rocm_clang.exists() else (str(amdclang) if amdclang.exists() else "hipcc")
    env = dict(os.environ)
    env["CXX"] = cxx
    env["PATH"] = f"/opt/rocm/bin:/opt/rocm/llvm/bin:{env.get('PATH', '')}"

    if not (bld_dir / "build.ninja").exists() or force_rebuild:
        if progress_cb:
            progress_cb(f"Configuring CMake for {gpu_arch} in {bld_dir}...")
        cfg_cmd = [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(src_dir),
            "-B",
            str(bld_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_PREFIX_PATH=/opt/rocm",
            f"-DGPU_TARGETS={gpu_arch}",
            "-DBUILD_DEV=OFF",
        ]
        subprocess.run(cfg_cmd, env=env, check=True)

    if progress_cb:
        progress_cb(f"Building target `{target}` (-j {jobs})...")
    subprocess.run(
        ["cmake", "--build", str(bld_dir), "--target", target, "-j", str(jobs)],
        env=env,
        check=True,
    )

    if not bin_path.exists():
        # Search build dir for executable in case it is not under bin/
        matches = list(bld_dir.rglob(target))
        execs = [m for m in matches if m.is_file() and os.access(m, os.X_OK)]
        if not execs:
            raise FileNotFoundError(f"Built target `{target}` not found under {bld_dir}")
        bin_path = execs[0]
    return bin_path
