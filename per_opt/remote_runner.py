"""Transparent execution orchestration across local GPU, Slurm (alola), and remote SSH (WSL -> alola)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analyzer import analyze_profile_manifest
from .pr_inspector import build_target, discover_targets_and_run_plan, ensure_worktree, fetch_pr_metadata
from .profiler import run_profile_session

DEFAULT_REMOTE_HOST = os.environ.get("PER_OPT_REMOTE", "muozturk@ctr2-alola-login-03.adc.amd.com")
DEFAULT_SLURM_GPU = os.environ.get("PER_OPT_GPU", "gfx950-mi355x")
DEFAULT_SLURM_PARTITION = os.environ.get("PER_OPT_PARTITION", "miopen")
DEFAULT_SLURM_ACCOUNT = os.environ.get("PER_OPT_ACCOUNT", "miopen")


def has_local_gpu() -> bool:
    return Path("/dev/kfd").exists() and (
        shutil.which("rocprofv3") is not None or Path("/opt/rocm/bin/rocprofv3").exists()
    )


def has_slurm() -> bool:
    return shutil.which("srun") is not None


def inside_slurm_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


def gpu_arch_from_gres(gpu_gres: str) -> str:
    # e.g. "gfx950-mi355x" -> "gfx950", "gfx942-mi300x" -> "gfx942", "gfx950" -> "gfx950"
    return gpu_gres.split("-")[0].split(":")[0]


def _dual_home_dirs() -> List[Path]:
    """Return home roots visible to both Markham login nodes and Austin compute nodes on alola."""
    home = Path.home()
    roots = [home]
    user = os.environ.get("USER", home.name)
    aus_home = Path("/home_aus/AMD") / user
    if aus_home.exists() and aus_home.resolve() != home.resolve():
        roots.append(aus_home)
    return roots


def _stage_file_to_all_homes(src: Path, rel_subpath: str) -> None:
    for root in _dual_home_dirs():
        dst = root / ".cache" / "per_opt" / rel_subpath
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)


def _stage_pkg_to_all_homes(pkg_root: Path) -> None:
    for root in _dual_home_dirs():
        dst = root / ".cache" / "per_opt" / "pkg" / "per_opt"
        if dst.resolve() == (pkg_root / "per_opt").resolve():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(pkg_root / "per_opt", dst)


def run_via_slurm(
    cmd: List[str],
    run_id: str,
    gpu_gres: str,
    partition: str,
    account: Optional[str],
    time_limit: str,
    cpus: int,
    pr_meta: Optional[Dict[str, Any]],
    run_plan: Optional[Dict[str, Any]],
    progress_cb=None,
) -> Dict[str, Any]:
    """Stage binary & per_opt package across alola homes, execute profiling via srun, return analysis bundle."""
    pkg_root = Path(__file__).resolve().parent.parent
    _stage_pkg_to_all_homes(pkg_root)

    # Stage executable if it points to a local file
    staged_cmd = list(cmd)
    exe_path = Path(cmd[0])
    if exe_path.exists() and exe_path.is_file():
        rel_bin = f"staged_bins/{run_id}/{exe_path.name}"
        _stage_file_to_all_homes(exe_path, rel_bin)
        staged_cmd[0] = f"$HOME/.cache/per_opt/{rel_bin}"

    # Stage PR metadata & run plan JSON
    meta_payload = {"pr_meta": pr_meta or {}, "run_plan": run_plan or {}}
    tmp_meta = Path(tempfile.gettempdir()) / f"per_opt_meta_{run_id}.json"
    tmp_meta.write_text(json.dumps(meta_payload))
    rel_meta = f"staged_meta/{run_id}.json"
    _stage_file_to_all_homes(tmp_meta, rel_meta)
    tmp_meta.unlink(missing_ok=True)

    # Build worker script staged to both homes so Austin and Markham nodes both see it
    quoted_args = " ".join(
        staged_cmd[0] if i == 0 and staged_cmd[0].startswith("$HOME/") else shlex.quote(arg)
        for i, arg in enumerate(staged_cmd)
    )
    worker_script = f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
export PYTHONPATH="$HOME/.cache/per_opt/pkg:${{PYTHONPATH:-}}"
OUT_DIR="$HOME/.cache/per_opt/runs/{run_id}"
mkdir -p "$OUT_DIR"
python3 -m per_opt.cli --_worker-run \\
  --_worker-out "$OUT_DIR" \\
  --_worker-meta "$HOME/.cache/per_opt/{rel_meta}" \\
  -- {quoted_args}
"""
    tmp_sh = Path(tempfile.gettempdir()) / f"per_opt_worker_{run_id}.sh"
    tmp_sh.write_text(worker_script)
    tmp_sh.chmod(0o755)
    rel_sh = f"staged_scripts/{run_id}.sh"
    _stage_file_to_all_homes(tmp_sh, rel_sh)
    tmp_sh.unlink(missing_ok=True)

    srun_cmd = ["srun"]
    if account:
        srun_cmd += ["-A", account]
    if partition:
        srun_cmd += ["-p", partition]
    srun_cmd += [
        f"--gres=gpu:{gpu_gres}:1",
        "-c",
        str(cpus),
        "-t",
        time_limit,
        "bash",
        "-lc",
        f"bash \"$HOME/.cache/per_opt/{rel_sh}\"",
    ]
    if progress_cb:
        progress_cb(
            f"Submitting Slurm profiling job ({partition}, gpu:{gpu_gres}:1)..."
        )
    subprocess.run(srun_cmd, check=True)

    # Locate resulting bundle.json across dual home mounts (Austin vs Markham)
    for root in _dual_home_dirs():
        cand = root / ".cache" / "per_opt" / "runs" / run_id / "bundle.json"
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        f"Slurm job finished but bundle.json for run {run_id} was not found under ~/.cache/per_opt/runs/"
    )


def run_local_or_slurm_pipeline(
    pr_url: Optional[str],
    custom_cmd: Optional[List[str]],
    gpu_gres: str,
    partition: str,
    account: Optional[str],
    target_override: Optional[str],
    run_args_override: Optional[List[str]],
    force_rebuild: bool,
    jobs: int,
    time_limit: str,
    pr_meta_preloaded: Optional[Dict[str, Any]] = None,
    progress_cb=None,
) -> Dict[str, Any]:
    """Run PR checkout + build + GPU profiling (directly if GPU present, else via Slurm)."""
    cache_root = Path.home() / ".cache" / "per_opt"
    cache_root.mkdir(parents=True, exist_ok=True)
    gpu_arch = gpu_arch_from_gres(gpu_gres)

    pr_meta: Optional[Dict[str, Any]] = pr_meta_preloaded
    run_plan: Dict[str, Any] = {}
    cmd_to_run: List[str]

    if pr_url:
        if pr_meta is None:
            if progress_cb:
                progress_cb(f"Fetching PR metadata for {pr_url}...")
            pr_meta = fetch_pr_metadata(pr_url)
        wt_dir = ensure_worktree(pr_meta, cache_root, progress_cb=progress_cb)
        run_plan = discover_targets_and_run_plan(
            pr_meta,
            worktree_dir=wt_dir,
            target_override=target_override,
            run_args_override=run_args_override,
        )
        target = run_plan.get("target")
        if not target:
            raise RuntimeError(
                f"Could not auto-detect an executable target from PR #{pr_meta.get('number')}. "
                "Please specify --target <cmake_target>."
            )
        if progress_cb:
            progress_cb(
                f"Auto-detected target `{target}` in `{run_plan['subproject']}` "
                f"with args {run_plan['run_args']} for {gpu_arch}"
            )
        bin_path = build_target(
            worktree_dir=wt_dir,
            subproject=run_plan["subproject"],
            target=target,
            gpu_arch=gpu_arch,
            cache_root=cache_root,
            pr_number=pr_meta["number"],
            jobs=jobs,
            force_rebuild=force_rebuild,
            progress_cb=progress_cb,
        )
        cmd_to_run = [str(bin_path), *run_plan["run_args"]]
    elif custom_cmd:
        cmd_to_run = list(custom_cmd)
    else:
        raise ValueError("Provide either a PR URL or --cmd.")

    run_id = f"{int(time.time())}_{os.getpid()}"
    # On a Slurm cluster login node (srun available, not inside a Slurm job), always dispatch to Slurm
    # so we allocate the requested GPU type (e.g. gfx950-mi355x) rather than running on a login node GPU.
    if has_slurm() and not inside_slurm_job():
        return run_via_slurm(
            cmd=cmd_to_run,
            run_id=run_id,
            gpu_gres=gpu_gres,
            partition=partition,
            account=account,
            time_limit=time_limit,
            cpus=8,
            pr_meta=pr_meta,
            run_plan=run_plan,
            progress_cb=progress_cb,
        )

    if has_local_gpu():
        out_dir = cache_root / "runs" / run_id
        manifest = run_profile_session(cmd_to_run, out_dir, progress_cb=progress_cb)
        bundle = analyze_profile_manifest(manifest, pr_meta=pr_meta, run_plan=run_plan)
        (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2))
        return bundle

    raise RuntimeError("Neither a local AMD GPU nor Slurm (`srun`) was detected on this host.")


def run_via_remote_ssh(
    remote_host: str,
    pr_url: Optional[str],
    custom_cmd: Optional[List[str]],
    gpu_gres: str,
    partition: str,
    account: Optional[str],
    target_override: Optional[str],
    run_args_override: Optional[List[str]],
    force_rebuild: bool,
    jobs: int,
    time_limit: str,
    progress_cb=None,
) -> Dict[str, Any]:
    """Delegate execution from a non-GPU workstation (e.g. WSL) to alola over SSH and return bundle JSON."""
    pr_meta: Optional[Dict[str, Any]] = None
    if pr_url:
        if progress_cb:
            progress_cb(f"Fetching PR metadata for {pr_url}...")
        pr_meta = fetch_pr_metadata(pr_url)

    run_id = f"remote_{int(time.time())}_{os.getpid()}"
    remote_bundle = f"/tmp/per_opt_bundle_{run_id}.json"
    remote_meta = f"/tmp/per_opt_prmeta_{run_id}.json"

    ssh_base = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        remote_host,
    ]

    # Sync local per_opt package to remote ~/.local/share/per_opt so remote always matches local version
    pkg_root = Path(__file__).resolve().parent.parent
    if progress_cb:
        progress_cb(f"Syncing per_opt runtime to {remote_host}...")
    tar_proc = subprocess.Popen(
        ["tar", "-C", str(pkg_root), "-cf", "-", "per_opt"],
        stdout=subprocess.PIPE,
    )
    sync_cmd = ssh_base + [
        "mkdir -p ~/.local/share/per_opt && tar -C ~/.local/share/per_opt -xf -"
    ]
    sync_proc = subprocess.run(sync_cmd, stdin=tar_proc.stdout, check=True)
    tar_proc.wait()

    if pr_meta is not None:
        p = subprocess.run(
            ssh_base + [f"cat > {shlex.quote(remote_meta)}"],
            input=json.dumps(pr_meta),
            text=True,
            check=True,
        )

    remote_args = [
        "PYTHONPATH=$HOME/.local/share/per_opt:${PYTHONPATH:-}",
        "python3",
        "-m",
        "per_opt.cli",
        "--gpu",
        shlex.quote(gpu_gres),
        "--partition",
        shlex.quote(partition),
        "--jobs",
        str(jobs),
        "--time",
        shlex.quote(time_limit),
        "--save-json",
        shlex.quote(remote_bundle),
        "--no-html",
    ]
    if account:
        remote_args += ["--account", shlex.quote(account)]
    if target_override:
        remote_args += ["--target", shlex.quote(target_override)]
    if run_args_override is not None:
        remote_args += ["--run-args", shlex.quote(" ".join(run_args_override))]
    if force_rebuild:
        remote_args.append("--rebuild")
    if pr_meta is not None:
        remote_args += ["--_pr-meta-file", shlex.quote(remote_meta)]
    if pr_url:
        remote_args.append(shlex.quote(pr_url))
    elif custom_cmd:
        remote_args += ["--cmd", shlex.quote(" ".join(custom_cmd))]

    if progress_cb:
        progress_cb(f"Running remote profiling pipeline on {remote_host} (GPU: {gpu_gres}, partition: {partition})...")
    subprocess.run(ssh_base + [" ".join(remote_args)], check=True)

    if progress_cb:
        progress_cb(f"Fetching profile bundle from {remote_host}...")
    fetch = subprocess.run(
        ssh_base + [f"cat {shlex.quote(remote_bundle)} && rm -f {shlex.quote(remote_bundle)} {shlex.quote(remote_meta)}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(fetch.stdout)
