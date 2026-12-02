"""GPU profiling runner: hardware telemetry, clean benchmark, rocprofv3 trace & multi-pass PMC."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Conflict-free multi-pass counter schedule respecting CDNA3/CDNA4 hardware block register limits:
#   <= 4 raw SQ counters, <= 4 TCC, <= 4 TCP, <= 2 TA, <= 2 TD, <= 2 GRBM per pass.
PMC_PASSES: List[Tuple[str, List[str]]] = [
    (
        "core_timing_hbm_l1",
        [
            "GRBM_COUNT",
            "GRBM_GUI_ACTIVE",
            "SQ_WAVES",
            "SQ_BUSY_CYCLES",
            "SQ_BUSY_CU_CYCLES",
            "SQ_WAVE_CYCLES",
            "FETCH_SIZE",
            "TCP_TOTAL_ACCESSES_sum",
            "TCP_TOTAL_CACHE_ACCESSES_sum",
            "TCP_TCC_READ_REQ_sum",
            "TCP_TCC_WRITE_REQ_sum",
            "TA_BUFFER_READ_WAVEFRONTS_sum",
            "TA_BUFFER_WRITE_WAVEFRONTS_sum",
            "TD_LOAD_WAVEFRONT_sum",
            "TD_STORE_WAVEFRONT_sum",
        ],
    ),
    (
        "occupancy_writes_tlb",
        [
            "OccupancyPercent",
            "MeanOccupancyPerCU",
            "WRITE_SIZE",
            "TCP_UTCL1_REQUEST_sum",
            "TCP_UTCL1_TRANSLATION_HIT_sum",
            "TCP_UTCL1_TRANSLATION_MISS_sum",
            "TCP_PENDING_STALL_CYCLES_sum",
            "TA_FLAT_READ_WAVEFRONTS_sum",
            "TA_FLAT_WRITE_WAVEFRONTS_sum",
        ],
    ),
    (
        "compute_util_l2",
        [
            "VALUBusy",
            "SALUBusy",
            "MfmaUtil",
            "TCC_HIT_sum",
            "TCC_MISS_sum",
            "TCC_REQ_sum",
            "TCC_WRITEBACK_sum",
            "TA_ADDR_STALLED_BY_TC_CYCLES_sum",
            "TA_DATA_STALLED_BY_TC_CYCLES_sum",
        ],
    ),
    (
        "mfma_mops_ea_rd",
        [
            "SQ_INSTS_VALU_MFMA_MOPS_BF16",
            "SQ_INSTS_VALU_MFMA_MOPS_F16",
            "SQ_INSTS_VALU_MFMA_MOPS_F32",
            "SQ_INSTS_VALU_MFMA_MOPS_F8",
            "TCC_EA0_RDREQ_sum",
            "TCC_EA0_RDREQ_32B_sum",
            "TCC_EA0_RDREQ_64B_sum",
            "TCC_EA0_RDREQ_128B_sum",
        ],
    ),
    (
        "mfma_insts_ea_wr",
        [
            "SQ_INSTS_MFMA",
            "SQ_INSTS_VALU_MFMA_BF16",
            "SQ_INSTS_VALU_MFMA_F16",
            "SQ_INSTS_VALU_MFMA_F32",
            "TCC_EA0_WRREQ_sum",
            "TCC_EA0_WRREQ_64B_sum",
            "TCC_BUSY_avr",
            "TCC_CYCLE_sum",
        ],
    ),
    (
        "inst_mix_a_dram_stalls",
        [
            "SQ_INSTS_VALU",
            "SQ_INSTS_SALU",
            "SQ_INSTS_SMEM",
            "SQ_INSTS_VMEM_RD",
            "TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum",
            "TCC_EA0_WRREQ_DRAM_CREDIT_STALL_sum",
            "TCC_EA0_WRREQ_STALL_sum",
            "TCC_NORMAL_EVICT_sum",
        ],
    ),
    (
        "inst_mix_b_mem_stall",
        [
            "SQ_INSTS_VMEM_WR",
            "SQ_INSTS_FLAT",
            "SQ_INSTS_LDS",
            "SQ_INSTS_LDS_LOAD",
            "MemUnitStalled",
            "TCP_TOTAL_READ_sum",
            "TCP_TOTAL_WRITE_sum",
        ],
    ),
    (
        "inst_mix_c_coalesce",
        [
            "SQ_INSTS_LDS_STORE",
            "SQ_INSTS_BRANCH",
            "SQ_INSTS_SENDMSG",
            "SQ_INSTS_VALU_CVT",
            "TA_BUFFER_COALESCED_READ_CYCLES_sum",
            "TA_BUFFER_COALESCED_WRITE_CYCLES_sum",
            "TD_COALESCABLE_WAVEFRONT_sum",
        ],
    ),
    (
        "valu_flops_extra",
        [
            "SQ_INSTS_VALU_FMA_F32",
            "SQ_INSTS_VALU_ADD_F32",
            "SQ_INSTS_VALU_INT32",
            "SQ_INSTS_VALU_FMA_F16",
            "TCC_READ_sum",
            "TCC_WRITE_sum",
            "TCC_BUBBLE_sum",
            "TCC_EA0_RDREQ_LEVEL_sum",
        ],
    ),
    (
        "lds_conflicts_waits",
        [
            "LDSBankConflict",
            "LdsUtil",
            "SQ_WAIT_ANY",
            "SQ_WAIT_INST_LDS",
            "TCC_EA0_WRREQ_LEVEL_sum",
        ],
    ),
    (
        "latencies_vmem_lds",
        [
            "VmemLatency",
            "LdsLatency",
        ],
    ),
    (
        "latencies_smem_ifetch_valu",
        [
            "SmemLatency",
            "InstrFetchLatency",
            "VALUUtilization",
        ],
    ),
]


def _rocm_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/rocm/bin:/opt/rocm/llvm/bin:{env.get('PATH', '')}"
    return env


def collect_hw_telemetry() -> Dict[str, Any]:
    """Collect live GPU hardware metadata via amd-smi / rocprofv3 --version."""
    env = _rocm_env()
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "rocm_version": "",
        "market_name": "",
        "arch": "",
        "power_cap_w": 0.0,
        "num_cu": 0,
        "rocprofv3_version": "",
    }

    rp = subprocess.run(["rocprofv3", "--version"], env=env, capture_output=True, text=True)
    if rp.returncode == 0:
        for line in rp.stdout.splitlines():
            if "rocm_version:" in line:
                info["rocm_version"] = line.split(":", 1)[1].strip()
            elif "version:" in line and "system_version" not in line and "compiler_version" not in line:
                info["rocprofv3_version"] = line.split(":", 1)[1].strip()

    smi = subprocess.run(
        ["amd-smi", "static", "--asic", "--limit", "--vram"],
        env=env,
        capture_output=True,
        text=True,
    )
    if smi.returncode == 0:
        for line in smi.stdout.splitlines():
            s = line.strip()
            if s.startswith("MARKET_NAME:") and not info["market_name"]:
                info["market_name"] = s.split(":", 1)[1].strip()
            elif s.startswith("TARGET_GRAPHICS_VERSION:") and not info["arch"]:
                info["arch"] = s.split(":", 1)[1].strip()
            elif s.startswith("NUM_COMPUTE_UNITS:") and not info["num_cu"]:
                try:
                    info["num_cu"] = int(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif s.startswith("SOCKET_POWER_LIMIT:") and not info["power_cap_w"]:
                m = re.search(r"(\d+(?:\.\d+)?)", s)
                if m:
                    info["power_cap_w"] = float(m.group(1))

    return info


def get_supported_counters() -> Optional[set]:
    """Query rocprofv3 -L to discover all counters supported on the active GPU."""
    env = _rocm_env()
    proc = subprocess.run(["rocprofv3", "-L"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    supported = set()
    for line in proc.stdout.splitlines():
        m = re.match(r"^\s*Counter_Name\s*:\s*(\S+)", line)
        if m:
            supported.add(m.group(1))
    return supported if supported else None


def run_profile_session(
    cmd: List[str],
    out_dir: Path,
    progress_cb=None,
) -> Dict[str, Any]:
    """Execute clean benchmark + rocprofv3 trace + multi-pass PMC collection."""
    env = _rocm_env()
    if not shutil.which("rocprofv3", path=env["PATH"]):
        raise RuntimeError(
            "rocprofv3 not found in PATH or /opt/rocm/bin on this GPU node."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "trace"
    pmc_dir = out_dir / "pmc"
    trace_dir.mkdir(parents=True, exist_ok=True)
    pmc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardware telemetry
    if progress_cb:
        progress_cb("Collecting GPU hardware telemetry (amd-smi / rocprofv3)...")
    hw_telemetry = collect_hw_telemetry()

    # 2. Clean unprofiled run (accurate production wall-clock benchmark times)
    if progress_cb:
        progress_cb(f"Running clean unprofiled baseline: {' '.join(cmd)}")
    clean_proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    (out_dir / "clean_stdout.txt").write_text(clean_proc.stdout)
    (out_dir / "clean_stderr.txt").write_text(clean_proc.stderr)
    if clean_proc.returncode != 0:
        raise RuntimeError(
            f"Target command failed (rc={clean_proc.returncode}):\n{clean_proc.stderr}\n{clean_proc.stdout}"
        )

    # 3. rocprofv3 kernel trace + memory copy + scratch + stats
    if progress_cb:
        progress_cb("Collecting rocprofv3 kernel dispatch trace & stats...")
    trace_cmd = [
        "rocprofv3",
        "--kernel-trace",
        "--memory-copy-trace",
        "--scratch-memory-trace",
        "--stats",
        "-f",
        "csv",
        "-d",
        str(trace_dir),
        "-o",
        "trace",
        "--",
        *cmd,
    ]
    trace_proc = subprocess.run(trace_cmd, env=env, capture_output=True, text=True)
    (out_dir / "trace.log").write_text(trace_proc.stdout + "\n" + trace_proc.stderr)
    if trace_proc.returncode != 0:
        raise RuntimeError(f"rocprofv3 trace failed (rc={trace_proc.returncode}): {trace_proc.stderr[-1000:]}")

    # 4. Query supported counters on this GPU
    supported = get_supported_counters()

    # 5. Multi-pass PMC collection (run each pass independently so a single unsupported counter never aborts all)
    pass_results: List[Dict[str, Any]] = []
    total_passes = len(PMC_PASSES)
    for idx, (pass_name, counters) in enumerate(PMC_PASSES, start=1):
        active_ctrs = [c for c in counters if supported is None or c in supported]
        if not active_ctrs:
            pass_results.append(
                {"pass": idx, "name": pass_name, "counters": [], "status": "skipped", "csv": None}
            )
            continue

        pdir = pmc_dir / f"p{idx:02d}_{pass_name}"
        pdir.mkdir(parents=True, exist_ok=True)
        pmc_file = pdir / "pmc.txt"
        pmc_file.write_text("pmc: " + " ".join(active_ctrs) + "\n")

        if progress_cb:
            progress_cb(
                f"Collecting hardware counters pass {idx}/{total_passes} ({pass_name}: {len(active_ctrs)} counters)..."
            )
        pmc_cmd = [
            "rocprofv3",
            "-i",
            str(pmc_file),
            "-f",
            "csv",
            "-d",
            str(pdir),
            "-o",
            f"p{idx:02d}",
            "--",
            *cmd,
        ]
        pproc = subprocess.run(pmc_cmd, env=env, capture_output=True, text=True)
        (pdir / "run.log").write_text(pproc.stdout + "\n" + pproc.stderr)
        csvs = sorted(str(p) for p in pdir.rglob("*counter_collection.csv"))
        if pproc.returncode == 0 and csvs:
            pass_results.append(
                {
                    "pass": idx,
                    "name": pass_name,
                    "counters": active_ctrs,
                    "status": "ok",
                    "csv": csvs[0],
                }
            )
        else:
            # Fallback: split pass in half if hardware block slot limit was exceeded on another GPU arch
            if len(active_ctrs) > 2:
                mid = len(active_ctrs) // 2
                sub_ok = []
                for sub_i, sub_ctrs in enumerate((active_ctrs[:mid], active_ctrs[mid:]), start=1):
                    sdir = pdir / f"sub{sub_i}"
                    sdir.mkdir(parents=True, exist_ok=True)
                    sfile = sdir / "pmc.txt"
                    sfile.write_text("pmc: " + " ".join(sub_ctrs) + "\n")
                    sproc = subprocess.run(
                        [
                            "rocprofv3",
                            "-i",
                            str(sfile),
                            "-f",
                            "csv",
                            "-d",
                            str(sdir),
                            "-o",
                            f"p{idx:02d}_s{sub_i}",
                            "--",
                            *cmd,
                        ],
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    (sdir / "run.log").write_text(sproc.stdout + "\n" + sproc.stderr)
                    scsvs = sorted(str(p) for p in sdir.rglob("*counter_collection.csv"))
                    if sproc.returncode == 0 and scsvs:
                        sub_ok.append((sub_ctrs, scsvs[0]))
                if sub_ok:
                    for sub_i, (sub_ctrs, scsv) in enumerate(sub_ok, start=1):
                        pass_results.append(
                            {
                                "pass": idx,
                                "name": f"{pass_name}_s{sub_i}",
                                "counters": sub_ctrs,
                                "status": "ok",
                                "csv": scsv,
                            }
                        )
                    continue

            pass_results.append(
                {
                    "pass": idx,
                    "name": pass_name,
                    "counters": active_ctrs,
                    "status": "failed",
                    "returncode": pproc.returncode,
                    "csv": None,
                }
            )

    manifest = {
        "cmd": cmd,
        "hw_telemetry": hw_telemetry,
        "clean_stdout": clean_proc.stdout,
        "trace_agent_info_csv": _find_one(trace_dir, "*agent_info.csv"),
        "trace_kernel_trace_csv": _find_one(trace_dir, "*kernel_trace.csv"),
        "trace_kernel_stats_csv": _find_one(trace_dir, "*kernel_stats.csv"),
        "trace_memory_copy_csv": _find_one(trace_dir, "*memory_copy_trace.csv"),
        "pmc_passes": pass_results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _find_one(root: Path, pattern: str) -> Optional[str]:
    matches = sorted(root.rglob(pattern))
    return str(matches[0]) if matches else None
