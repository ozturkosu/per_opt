"""CLI entry point for `per_opt`."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from .analyzer import analyze_profile_manifest
from .html_report import render_html_report
from .pr_inspector import parse_pr_url
from .profiler import run_profile_session
from .remote_runner import (
    DEFAULT_REMOTE_HOST,
    DEFAULT_SLURM_ACCOUNT,
    DEFAULT_SLURM_GPU,
    DEFAULT_SLURM_PARTITION,
    has_local_gpu,
    has_slurm,
    run_local_or_slurm_pipeline,
    run_via_remote_ssh,
)


def _log(msg: str) -> None:
    print(f"[per_opt] {msg}", file=sys.stderr, flush=True)


def _default_output_path(pr_url: Optional[str], from_json: Optional[str]) -> Path:
    if pr_url:
        _, _, num = parse_pr_url(pr_url)
        return Path.cwd() / f"per_opt_pr{num}.html"
    if from_json:
        return Path(from_json).with_suffix(".html")
    return Path.cwd() / "per_opt_report.html"


def _copy_to_windows_desktop(html_path: Path) -> Optional[Path]:
    candidates = [
        Path(f"/mnt/c/Users/{os.environ.get('USER', 'muozturk')}/OneDrive - Advanced Micro Devices Inc/Desktop"),
        Path(f"/mnt/c/Users/{os.environ.get('USER', 'muozturk')}/Desktop"),
    ]
    for d in candidates:
        if d.exists() and d.is_dir():
            dst = d / html_path.name
            shutil.copy2(html_path, dst)
            return dst
    return None


def _run_worker(out_dir: Path, meta_file: Path, cmd: List[str]) -> int:
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    manifest = run_profile_session(cmd, out_dir, progress_cb=_log)
    bundle = analyze_profile_manifest(
        manifest,
        pr_meta=meta.get("pr_meta"),
        run_plan=meta.get("run_plan"),
    )
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Internal worker mode invoked inside Slurm GPU allocations
    if "--_worker-run" in argv:
        sep = argv.index("--")
        worker_flags = argv[:sep]
        worker_cmd = argv[sep + 1 :]
        wp = argparse.ArgumentParser(add_help=False)
        wp.add_argument("--_worker-run", action="store_true")
        wp.add_argument("--_worker-out", required=True)
        wp.add_argument("--_worker-meta", required=True)
        wargs = wp.parse_args(worker_flags)
        return _run_worker(Path(wargs._worker_out), Path(wargs._worker_meta), worker_cmd)

    parser = argparse.ArgumentParser(
        prog="per_opt",
        description=(
            "Nsight-Compute-style ROCm kernel performance analyzer: "
            "profiles a GitHub PR or command with rocprofv3, computes hierarchical roofline "
            "& all hardware counters, and generates an interactive HTML optimization report."
        ),
    )
    parser.add_argument(
        "pr_url",
        nargs="?",
        help="GitHub PR URL (e.g. https://github.com/ROCm/rocm-libraries/pull/16494)",
    )
    parser.add_argument("-o", "--output", help="Output HTML report path (default: ./per_opt_pr<N>.html)")
    parser.add_argument("--save-json", help="Also save structured analysis bundle JSON to this path")
    parser.add_argument("--from-json", help="Regenerate HTML report from an existing bundle JSON without re-profiling")
    parser.add_argument("--cmd", help="Profile an explicit executable command instead of a PR URL")
    parser.add_argument("--target", help="Override auto-detected CMake build target")
    parser.add_argument("--run-args", help="Override auto-detected runtime args (e.g. '--benchmark')")
    parser.add_argument("--gpu", default=DEFAULT_SLURM_GPU, help=f"Slurm GPU GRES / arch (default: {DEFAULT_SLURM_GPU})")
    parser.add_argument("--partition", default=DEFAULT_SLURM_PARTITION, help=f"Slurm partition (default: {DEFAULT_SLURM_PARTITION})")
    parser.add_argument("--account", default=DEFAULT_SLURM_ACCOUNT, help=f"Slurm account (default: {DEFAULT_SLURM_ACCOUNT})")
    parser.add_argument("--remote", default=DEFAULT_REMOTE_HOST, help=f"Remote GPU cluster login host when run without GPU/Slurm (default: {DEFAULT_REMOTE_HOST})")
    parser.add_argument("--jobs", type=int, default=16, help="Parallel build jobs (default: 16)")
    parser.add_argument("--time", default="15:00", help="Slurm job time limit (default: 15:00)")
    parser.add_argument("--rebuild", action="store_true", help="Force clean CMake reconfigure & rebuild")
    parser.add_argument("--desktop", action="store_true", help="Copy generated HTML report to Windows Desktop (WSL)")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML rendering (useful with --save-json)")
    parser.add_argument("--_pr-meta-file", help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args.from_json:
        bundle = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
    else:
        if not args.pr_url and not args.cmd:
            parser.error("Specify a GitHub PR URL, --cmd, or --from-json.")

        custom_cmd = shlex.split(args.cmd) if args.cmd else None
        run_args_override = shlex.split(args.run_args) if args.run_args is not None else None
        pr_meta_preloaded = (
            json.loads(Path(args._pr_meta_file).read_text(encoding="utf-8"))
            if args._pr_meta_file and Path(args._pr_meta_file).exists()
            else None
        )

        if has_local_gpu() or has_slurm():
            bundle = run_local_or_slurm_pipeline(
                pr_url=args.pr_url,
                custom_cmd=custom_cmd,
                gpu_gres=args.gpu,
                partition=args.partition,
                account=args.account,
                target_override=args.target,
                run_args_override=run_args_override,
                force_rebuild=args.rebuild,
                jobs=args.jobs,
                time_limit=args.time,
                pr_meta_preloaded=pr_meta_preloaded,
                progress_cb=_log,
            )
        else:
            bundle = run_via_remote_ssh(
                remote_host=args.remote,
                pr_url=args.pr_url,
                custom_cmd=custom_cmd,
                gpu_gres=args.gpu,
                partition=args.partition,
                account=args.account,
                target_override=args.target,
                run_args_override=run_args_override,
                force_rebuild=args.rebuild,
                jobs=args.jobs,
                time_limit=args.time,
                progress_cb=_log,
            )

    if args.save_json:
        jp = Path(args.save_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        _log(f"Saved JSON bundle: {jp.resolve()}")

    if not args.no_html:
        out_html = Path(args.output) if args.output else _default_output_path(args.pr_url, args.from_json)
        render_html_report(bundle, out_html)
        _log(f"Generated HTML report: {out_html.resolve()}")
        if args.desktop:
            desk = _copy_to_windows_desktop(out_html)
            if desk:
                _log(f"Copied HTML report to Windows Desktop: {desk}")
        print(str(out_html.resolve()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
