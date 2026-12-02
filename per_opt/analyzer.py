"""Parse rocprofv3 CSV outputs, compute Nsight-style derived metrics, roofline, and optimization strategies."""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .arch_specs import ArchSpec, build_arch_spec, compute_occupancy_limits


HELPER_PATTERNS = (
    "::fill(",
    "::compare(",
    "reference_gemm",
    "naive_gemm",
    "permute_reference",
    "__hip_fill",
    "__amd_rocclr_",
    "verify",
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _median_steady(vals: List[float]) -> float:
    if not vals:
        return 0.0
    sample = vals[1:] if len(vals) >= 5 else vals
    return float(statistics.median(sample))


def shorten_kernel_name(raw_name: str) -> str:
    """Produce a readable, Nsight-friendly short label for C++/CK-Tile demangled kernel names."""
    s = raw_name.strip()
    if "astationary" in s:
        if "repack" in s:
            return "astationary::repack_weight"
        if "kernel" in s:
            return "A-Stationary Fused GEMM+Permute"
    if "GemmEPermuteKernel" in s:
        return "GemmEPermuteKernel (Library Fused)"
    if "prepermute_kernel" in s or "prepermute_weight" in s:
        return "prepermute_weight"
    if "WeightPreshufflePipeline" in s:
        return "WeightPreshuffle GemmKernel (Baseline)"
    if "GemmPipelineAgBgCrCompV3" in s and "GemmKernel" in s:
        return "CompV3 GemmKernel (Baseline)"
    if "GemmPipelineAgBgCrCompTDMRunAhead" in s and "GemmKernel" in s:
        return "TDM RunAhead GemmKernel (Baseline)"
    if "ElementWiseKernel" in s:
        return "ElementWiseKernel (Permute Baseline)"
    if "reference_gemm" in s:
        return "reference_gemm_gpu (Oracle)"
    if "naive_gemm_kernel" in s:
        return "naive_gemm_kernel (Reference Oracle)"
    if "permute_reference" in s:
        return "permute_reference (Oracle)"
    if "::fill(" in s:
        return "fill (Init Helper)"
    if "::compare(" in s:
        return "compare (Verify Helper)"

    m = re.search(r"ck_tile::kentry<\d+,\s*([A-Za-z0-9_:]+)", s)
    if m:
        base = m.group(1).split("::")[-1]
        pm = re.search(r"ck_tile::([A-Za-z0-9_]*Pipeline[A-Za-z0-9_]*)", s)
        if pm:
            return f"{base} [{pm.group(1)}]"
        return base

    no_args = s.split("(")[0].strip()
    no_ret = no_args.split()[-1] if " " in no_args else no_args
    short = re.sub(r"<.*>", "", no_ret)
    return short if len(short) <= 56 else short[:53] + "..."


def is_helper_kernel(raw_name: str) -> bool:
    low = raw_name.lower()
    return any(p in low for p in HELPER_PATTERNS)


def parse_agent_info_csv(csv_path: Optional[str]) -> Dict[str, Any]:
    if not csv_path or not Path(csv_path).exists():
        return {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("Agent_Type", "")).strip().upper() == "GPU":
                return dict(row)
    return {}


def parse_benchmark_stdout(stdout: str) -> List[Dict[str, Any]]:
    """Parse clean benchmark summary lines (e.g. `  A-stationary fused   571.6 us  2.38x`)."""
    rows: List[Dict[str, Any]] = []
    pat = re.compile(
        r"^\s{2,}(.+?)\s{2,}(\d+(?:\.\d+)?)\s*(us|ms)\s*(?:(\d+(?:\.\d+)?)x)?\s*$"
    )
    for line in stdout.splitlines():
        m = pat.match(line)
        if m:
            name = m.group(1).strip()
            val = float(m.group(2))
            unit = m.group(3)
            if unit == "ms":
                val *= 1000.0
            speedup = float(m.group(4)) if m.group(4) else None
            rows.append({"path": name, "median_us": round(val, 2), "speedup": speedup})
    return rows


def parse_kernel_trace_csv(csv_path: Optional[str]) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    """Aggregate kernel dispatches grouped by (Kernel_Name, total_grid_threads, total_wg_threads)."""
    if not csv_path or not Path(csv_path).exists():
        return {}

    groups: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Kernel_Name", "").strip()
            if not name:
                continue
            gx = _safe_int(row.get("Grid_Size_X", 1), 1)
            gy = _safe_int(row.get("Grid_Size_Y", 1), 1)
            gz = _safe_int(row.get("Grid_Size_Z", 1), 1)
            wx = _safe_int(row.get("Workgroup_Size_X", 1), 1)
            wy = _safe_int(row.get("Workgroup_Size_Y", 1), 1)
            wz = _safe_int(row.get("Workgroup_Size_Z", 1), 1)
            grid_threads = gx * gy * gz
            wg_threads = wx * wy * wz
            key = (name, grid_threads, wg_threads)

            start_ns = _safe_int(row.get("Start_Timestamp", 0))
            end_ns = _safe_int(row.get("End_Timestamp", 0))
            dur_ns = max(0, end_ns - start_ns)

            g = groups.get(key)
            if g is None:
                g = {
                    "raw_name": name,
                    "grid_dims": [gx, gy, gz],
                    "wg_dims": [wx, wy, wz],
                    "grid_threads": grid_threads,
                    "wg_threads": wg_threads,
                    "grid_workgroups": max(1, grid_threads // max(1, wg_threads)),
                    "lds_bytes": _safe_int(row.get("LDS_Block_Size", 0)),
                    "scratch_bytes": _safe_int(row.get("Scratch_Size", 0)),
                    "vgpr_count": _safe_int(row.get("VGPR_Count", 0)),
                    "agpr_count": _safe_int(row.get("Accum_VGPR_Count", 0)),
                    "sgpr_count": _safe_int(row.get("SGPR_Count", 0)),
                    "durations_ns": [],
                }
                groups[key] = g
            g["durations_ns"].append(float(dur_ns))
    return groups


def parse_pmc_csvs(
    pmc_passes: List[Dict[str, Any]],
) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    """Parse all rocprofv3 counter_collection.csv passes and merge per (Kernel_Name, Grid_Size, Workgroup_Size)."""
    ctr_samples: Dict[Tuple[str, int, int], Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    pmc_durations: Dict[Tuple[str, int, int], List[float]] = defaultdict(list)
    meta_fallback: Dict[Tuple[str, int, int], Dict[str, int]] = {}

    for p in pmc_passes:
        csv_path = p.get("csv")
        if not csv_path or not Path(csv_path).exists():
            continue
        seen_dispatch_in_pass: Dict[Tuple[str, int, int], set] = defaultdict(set)
        with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("Kernel_Name", "").strip()
                if not name:
                    continue
                grid_sz = _safe_int(row.get("Grid_Size", 1), 1)
                wg_sz = _safe_int(row.get("Workgroup_Size", 1), 1)
                key = (name, grid_sz, wg_sz)

                cname = row.get("Counter_Name", "").strip()
                cval = _safe_float(row.get("Counter_Value", 0.0))
                if cname:
                    ctr_samples[key][cname].append(cval)

                disp_id = row.get("Dispatch_Id", "")
                if disp_id not in seen_dispatch_in_pass[key]:
                    seen_dispatch_in_pass[key].add(disp_id)
                    st = _safe_int(row.get("Start_Timestamp", 0))
                    en = _safe_int(row.get("End_Timestamp", 0))
                    if en > st:
                        pmc_durations[key].append(float(en - st))
                    if key not in meta_fallback:
                        meta_fallback[key] = {
                            "lds_bytes": _safe_int(row.get("LDS_Block_Size", 0)),
                            "scratch_bytes": _safe_int(row.get("Scratch_Size", 0)),
                            "vgpr_count": _safe_int(row.get("VGPR_Count", 0)),
                            "agpr_count": _safe_int(row.get("Accum_VGPR_Count", 0)),
                            "sgpr_count": _safe_int(row.get("SGPR_Count", 0)),
                        }

    merged: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for key, cmap in ctr_samples.items():
        counters_med = {cname: _median_steady(vals) for cname, vals in cmap.items()}
        merged[key] = {
            "counters": counters_med,
            "pmc_duration_ns": _median_steady(pmc_durations.get(key, [])),
            "meta": meta_fallback.get(key, {}),
        }
    return merged


def _select_dominant_configs(
    trace_groups: Dict[Tuple[str, int, int], Dict[str, Any]],
    pmc_groups: Dict[Tuple[str, int, int], Dict[str, Any]],
) -> List[Tuple[Tuple[str, int, int], Dict[str, Any], Dict[str, Any]]]:
    """Pick the dominant (highest total GPU time) grid/wg config per unique kernel name."""
    by_name: Dict[str, List[Tuple[float, Tuple[str, int, int]]]] = defaultdict(list)
    all_keys = set(trace_groups.keys()) | set(pmc_groups.keys())
    for key in all_keys:
        tg = trace_groups.get(key)
        total_ns = sum(tg["durations_ns"]) if tg else pmc_groups[key].get("pmc_duration_ns", 0.0)
        by_name[key[0]].append((total_ns, key))

    selected = []
    for name, items in by_name.items():
        items.sort(key=lambda x: x[0], reverse=True)
        best_key = items[0][1]
        tg = trace_groups.get(best_key)
        pg = pmc_groups.get(best_key, {"counters": {}, "pmc_duration_ns": 0.0, "meta": {}})
        if tg is None:
            meta = pg.get("meta", {})
            tg = {
                "raw_name": best_key[0],
                "grid_dims": [best_key[1], 1, 1],
                "wg_dims": [best_key[2], 1, 1],
                "grid_threads": best_key[1],
                "wg_threads": best_key[2],
                "grid_workgroups": max(1, best_key[1] // max(1, best_key[2])),
                "lds_bytes": meta.get("lds_bytes", 0),
                "scratch_bytes": meta.get("scratch_bytes", 0),
                "vgpr_count": meta.get("vgpr_count", 0),
                "agpr_count": meta.get("agpr_count", 0),
                "sgpr_count": meta.get("sgpr_count", 0),
                "durations_ns": [pg.get("pmc_duration_ns", 0.0)],
            }
        selected.append((best_key, tg, pg))

    selected.sort(key=lambda x: sum(x[1]["durations_ns"]), reverse=True)
    return selected


def _analyze_single_kernel(
    spec: ArchSpec,
    trace_g: Dict[str, Any],
    pmc_g: Dict[str, Any],
    total_gpu_ns: float,
) -> Dict[str, Any]:
    raw_name = trace_g["raw_name"]
    short_name = shorten_kernel_name(raw_name)
    helper = is_helper_kernel(raw_name)

    durs_ns = trace_g["durations_ns"]
    calls = len(durs_ns)
    tot_ns = sum(durs_ns)
    med_ns = _median_steady(durs_ns)
    avg_ns = tot_ns / calls if calls else 0.0
    min_ns = min(durs_ns) if durs_ns else 0.0
    max_ns = max(durs_ns) if durs_ns else 0.0
    pct_gpu_time = (100.0 * tot_ns / total_gpu_ns) if total_gpu_ns > 0 else 0.0

    c = pmc_g.get("counters", {})
    pmc_dur_ns = pmc_g.get("pmc_duration_ns", 0.0)
    eff_dur_ns = med_ns if med_ns > 0 else pmc_dur_ns
    clk_ref_ns = pmc_dur_ns if pmc_dur_ns > 0 else eff_dur_ns

    grbm_active = c.get("GRBM_GUI_ACTIVE", 0.0)
    if grbm_active > 0 and clk_ref_ns > 0:
        # On multi-XCD GPUs (e.g. MI300X / MI355X with Num_Xcc=8), GRBM_GUI_ACTIVE is summed across XCDs
        xcc_div = max(1, spec.num_xcc)
        eff_clock_mhz = (grbm_active / xcc_div) / (clk_ref_ns * 1e-3)
        # If single-XCD counter was reported (ratio unexpectedly tiny), fall back to unscaled
        if xcc_div > 1 and eff_clock_mhz < spec.peak_clock_mhz * 0.25:
            cand = grbm_active / (clk_ref_ns * 1e-3)
            if cand <= spec.peak_clock_mhz * 1.15:
                eff_clock_mhz = cand
        if eff_clock_mhz > spec.peak_clock_mhz * 1.15:
            eff_clock_mhz = spec.peak_clock_mhz
    else:
        eff_clock_mhz = spec.peak_clock_mhz
    clock_ratio_pct = (
        100.0 * eff_clock_mhz / spec.peak_clock_mhz if spec.peak_clock_mhz > 0 else 100.0
    )

    # --- Compute / FLOPs ---
    mfma_bf16_flops = c.get("SQ_INSTS_VALU_MFMA_MOPS_BF16", 0.0) * 512.0
    mfma_fp16_flops = c.get("SQ_INSTS_VALU_MFMA_MOPS_F16", 0.0) * 512.0
    mfma_fp32_flops = c.get("SQ_INSTS_VALU_MFMA_MOPS_F32", 0.0) * 512.0
    mfma_fp8_flops = c.get("SQ_INSTS_VALU_MFMA_MOPS_F8", 0.0) * 512.0
    mfma_total_flops = mfma_bf16_flops + mfma_fp16_flops + mfma_fp32_flops + mfma_fp8_flops

    valu_fp32_flops = (
        c.get("SQ_INSTS_VALU_FMA_F32", 0.0) * 2.0 + c.get("SQ_INSTS_VALU_ADD_F32", 0.0)
    ) * spec.wave_size
    valu_fp16_flops = (c.get("SQ_INSTS_VALU_FMA_F16", 0.0) * 2.0) * spec.wave_size
    valu_int32_ops = c.get("SQ_INSTS_VALU_INT32", 0.0) * spec.wave_size
    total_flops = mfma_total_flops + valu_fp32_flops + valu_fp16_flops

    if mfma_fp8_flops > 0 and mfma_fp8_flops >= max(mfma_bf16_flops, mfma_fp16_flops, mfma_fp32_flops):
        dom_dtype = "fp8"
        dom_label = "MFMA FP8"
    elif mfma_bf16_flops > 0 and mfma_bf16_flops >= max(mfma_fp16_flops, mfma_fp32_flops):
        dom_dtype = "bf16"
        dom_label = "MFMA BF16"
    elif mfma_fp16_flops > 0 and mfma_fp16_flops >= mfma_fp32_flops:
        dom_dtype = "fp16"
        dom_label = "MFMA FP16"
    elif mfma_fp32_flops > 0:
        dom_dtype = "mfma_fp32"
        dom_label = "MFMA FP32"
    else:
        dom_dtype = "valu_fp32"
        dom_label = "VALU FP32"

    peak_tflops_boost = spec.peak_tflops(dom_dtype)
    peak_tflops_eff = spec.peak_tflops(dom_dtype, clock_mhz=eff_clock_mhz)
    achieved_tflops = (total_flops / (eff_dur_ns * 1e3)) if eff_dur_ns > 0 else 0.0
    mfma_tflops = (mfma_total_flops / (eff_dur_ns * 1e3)) if eff_dur_ns > 0 else 0.0
    compute_sol_peak_pct = (
        100.0 * achieved_tflops / peak_tflops_boost if peak_tflops_boost > 0 else 0.0
    )
    compute_sol_eff_pct = (
        100.0 * achieved_tflops / peak_tflops_eff if peak_tflops_eff > 0 else 0.0
    )

    # --- Memory Hierarchy ---
    hbm_read_bytes = c.get("FETCH_SIZE", 0.0) * 1024.0
    hbm_write_bytes = c.get("WRITE_SIZE", 0.0) * 1024.0
    hbm_total_bytes = hbm_read_bytes + hbm_write_bytes
    hbm_read_bw_gbs = (hbm_read_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    hbm_write_bw_gbs = (hbm_write_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    hbm_bw_gbs = (hbm_total_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    hbm_sol_pct = (
        100.0 * hbm_bw_gbs / spec.peak_hbm_bw_gbs if spec.peak_hbm_bw_gbs > 0 else 0.0
    )
    hbm_ai = (total_flops / hbm_total_bytes) if hbm_total_bytes > 0 else 0.0

    ea_rd_32b = c.get("TCC_EA0_RDREQ_32B_sum", 0.0)
    ea_rd_64b = c.get("TCC_EA0_RDREQ_64B_sum", 0.0)
    ea_rd_128b = c.get("TCC_EA0_RDREQ_128B_sum", 0.0)
    ea_wr_total = c.get("TCC_EA0_WRREQ_sum", 0.0)
    ea_wr_64b = c.get("TCC_EA0_WRREQ_64B_sum", 0.0)
    ea_wr_32b = max(0.0, ea_wr_total - ea_wr_64b)

    # L2 Cache (TCC)
    tcc_hit = c.get("TCC_HIT_sum", 0.0)
    tcc_miss = c.get("TCC_MISS_sum", 0.0)
    tcc_hm_total = tcc_hit + tcc_miss
    l2_hit_rate_pct = (100.0 * tcc_hit / tcc_hm_total) if tcc_hm_total > 0 else 0.0
    tcc_reqs = c.get("TCC_REQ_sum", 0.0) or tcc_hm_total
    tcc_read = c.get("TCC_READ_sum", 0.0)
    tcc_write = c.get("TCC_WRITE_sum", 0.0)
    l2_total_bytes = max(
        hbm_total_bytes,
        (tcc_read + tcc_write) * 64.0 if (tcc_read + tcc_write) > 0 else tcc_reqs * 64.0,
    )
    l2_bw_gbs = (l2_total_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    l2_sol_pct = (100.0 * l2_bw_gbs / spec.peak_l2_bw_gbs) if spec.peak_l2_bw_gbs > 0 else 0.0
    l2_ai = (total_flops / l2_total_bytes) if l2_total_bytes > 0 else 0.0

    # L1 Cache (TCP)
    tcp_accesses = c.get("TCP_TOTAL_ACCESSES_sum", 0.0)
    tcp_cache_acc = c.get("TCP_TOTAL_CACHE_ACCESSES_sum", 0.0)
    tcp_tcc_rd = c.get("TCP_TCC_READ_REQ_sum", 0.0)
    tcp_tcc_wr = c.get("TCP_TCC_WRITE_REQ_sum", 0.0)
    tcp_tcc_total = tcp_tcc_rd + tcp_tcc_wr
    if tcp_cache_acc > 0:
        l1_hit_rate_pct = max(0.0, min(100.0, 100.0 * (1.0 - tcp_tcc_total / tcp_cache_acc)))
    else:
        l1_hit_rate_pct = 0.0
    l1_total_bytes = tcp_accesses * 64.0
    l1_bw_gbs = (l1_total_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    l1_sol_pct = (100.0 * l1_bw_gbs / spec.peak_l1_bw_gbs) if spec.peak_l1_bw_gbs > 0 else 0.0
    l1_ai = (total_flops / l1_total_bytes) if l1_total_bytes > 0 else 0.0

    # TLB (UTCL1)
    utcl1_hit = c.get("TCP_UTCL1_TRANSLATION_HIT_sum", 0.0)
    utcl1_miss = c.get("TCP_UTCL1_TRANSLATION_MISS_sum", 0.0)
    utcl1_total = utcl1_hit + utcl1_miss
    tlb_hit_rate_pct = (100.0 * utcl1_hit / utcl1_total) if utcl1_total > 0 else 100.0

    ta_buf_rd = c.get("TA_BUFFER_READ_WAVEFRONTS_sum", 0.0)
    ta_buf_wr = c.get("TA_BUFFER_WRITE_WAVEFRONTS_sum", 0.0)
    ta_flat_rd = c.get("TA_FLAT_READ_WAVEFRONTS_sum", 0.0)
    ta_flat_wr = c.get("TA_FLAT_WRITE_WAVEFRONTS_sum", 0.0)
    td_load = c.get("TD_LOAD_WAVEFRONT_sum", 0.0)
    td_store = c.get("TD_STORE_WAVEFRONT_sum", 0.0)
    td_coal = c.get("TD_COALESCABLE_WAVEFRONT_sum", 0.0)
    td_total_wf = td_load + td_store
    coalesce_pct = (
        min(100.0, 100.0 * td_coal / td_total_wf) if td_total_wf > 0 and td_coal > 0 else None
    )

    sq_vmem_rd = c.get("SQ_INSTS_VMEM_RD", 0.0)
    sq_vmem_wr = c.get("SQ_INSTS_VMEM_WR", 0.0)
    sq_flat = c.get("SQ_INSTS_FLAT", 0.0)
    # On CDNA, global_load/global_store increment BOTH SQ_INSTS_VMEM_* and SQ_INSTS_FLAT,
    # so divide HBM write bytes by SQ_INSTS_VMEM_WR (or SQ_INSTS_FLAT only if VMEM_WR==0).
    wr_insts = sq_vmem_wr if sq_vmem_wr > 0 else sq_flat
    rd_insts = sq_vmem_rd if sq_vmem_rd > 0 else sq_flat
    bytes_per_lane_write = (
        hbm_write_bytes / (wr_insts * spec.wave_size)
        if wr_insts > 0 and hbm_write_bytes > 0
        else None
    )
    bytes_per_lane_read = (
        hbm_read_bytes / (rd_insts * spec.wave_size)
        if rd_insts > 0 and hbm_read_bytes > 0
        else None
    )

    # LDS
    lds_util_pct = c.get("LdsUtil", 0.0)
    lds_bank_conflict_pct = c.get("LDSBankConflict", 0.0)
    sq_lds_insts = c.get("SQ_INSTS_LDS", 0.0)
    if lds_util_pct > 0:
        lds_bw_gbs = spec.bw_at_clock("lds", eff_clock_mhz) * (lds_util_pct / 100.0)
        lds_total_bytes = lds_bw_gbs * eff_dur_ns
    else:
        lds_total_bytes = sq_lds_insts * spec.wave_size * 4.0
        lds_bw_gbs = (lds_total_bytes / eff_dur_ns) if eff_dur_ns > 0 else 0.0
    lds_sol_pct = (100.0 * lds_bw_gbs / spec.peak_lds_bw_gbs) if spec.peak_lds_bw_gbs > 0 else 0.0
    lds_ai = (total_flops / lds_total_bytes) if lds_total_bytes > 0 else 0.0

    # Core utilization & occupancy
    mfma_util_pct = c.get("MfmaUtil", 0.0)
    valu_busy_pct = c.get("VALUBusy", 0.0)
    salu_busy_pct = c.get("SALUBusy", 0.0)
    valu_active_threads_pct = c.get("VALUUtilization", 0.0)
    achieved_occ_pct = c.get("OccupancyPercent", 0.0)
    mean_occ_per_cu = c.get("MeanOccupancyPerCU", 0.0)
    sq_waves = c.get("SQ_WAVES", 0.0)

    occ_model = compute_occupancy_limits(
        spec=spec,
        workgroup_size=trace_g["wg_threads"],
        vgpr_count=trace_g["vgpr_count"],
        agpr_count=trace_g["agpr_count"],
        sgpr_count=trace_g["sgpr_count"],
        lds_bytes=trace_g["lds_bytes"],
        grid_workgroups=trace_g["grid_workgroups"],
    )

    # Instruction Mix
    sq_mfma = c.get("SQ_INSTS_MFMA", 0.0)
    sq_valu_all = c.get("SQ_INSTS_VALU", 0.0)
    sq_valu_non_mfma = max(0.0, sq_valu_all - sq_mfma)
    sq_salu = c.get("SQ_INSTS_SALU", 0.0)
    sq_smem = c.get("SQ_INSTS_SMEM", 0.0)
    sq_branch = c.get("SQ_INSTS_BRANCH", 0.0)
    sq_sendmsg = c.get("SQ_INSTS_SENDMSG", 0.0)
    sq_cvt = c.get("SQ_INSTS_VALU_CVT", 0.0)
    inst_counts = {
        "MFMA": sq_mfma,
        "VALU (non-MFMA)": sq_valu_non_mfma,
        "SALU": sq_salu,
        "VMEM Read": sq_vmem_rd,
        "VMEM Write": sq_vmem_wr,
        "SMEM": sq_smem,
        "LDS": sq_lds_insts,
        "Branch": sq_branch,
        "SendMsg/Barrier": sq_sendmsg,
    }
    # Only list FLAT separately if VMEM_RD/WR didn't already account for it
    flat_only = max(0.0, sq_flat - (sq_vmem_rd + sq_vmem_wr))
    if flat_only > 0:
        inst_counts["FLAT (other)"] = flat_only
    inst_total = sum(inst_counts.values())
    inst_mix = [
        {
            "category": k,
            "count": round(v, 1),
            "pct": round(100.0 * v / inst_total, 2) if inst_total > 0 else 0.0,
        }
        for k, v in inst_counts.items()
        if v > 0
    ]
    inst_mix.sort(key=lambda x: x["count"], reverse=True)

    # Stalls & Latencies
    sq_wave_cycles = c.get("SQ_WAVE_CYCLES", 0.0)
    sq_wait_any = c.get("SQ_WAIT_ANY", 0.0)
    sq_wait_lds = c.get("SQ_WAIT_INST_LDS", 0.0)
    wait_any_pct = (100.0 * sq_wait_any / sq_wave_cycles) if sq_wave_cycles > 0 else 0.0
    wait_lds_pct = (100.0 * sq_wait_lds / sq_wave_cycles) if sq_wave_cycles > 0 else 0.0
    tcc_cycles = c.get("TCC_CYCLE_sum", 0.0)
    ea_rd_stall_pct = (
        100.0 * c.get("TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum", 0.0) / tcc_cycles
        if tcc_cycles > 0
        else 0.0
    )
    ea_wr_stall_pct = (
        100.0 * c.get("TCC_EA0_WRREQ_DRAM_CREDIT_STALL_sum", 0.0) / tcc_cycles
        if tcc_cycles > 0
        else 0.0
    )
    ea_wr_any_stall_pct = (
        100.0 * c.get("TCC_EA0_WRREQ_STALL_sum", 0.0) / tcc_cycles
        if tcc_cycles > 0
        else 0.0
    )
    mem_unit_stalled_pct = c.get("MemUnitStalled", 0.0)
    vmem_latency = c.get("VmemLatency", 0.0)
    lds_latency = c.get("LdsLatency", 0.0)
    smem_latency = c.get("SmemLatency", 0.0)
    ifetch_latency = c.get("InstrFetchLatency", 0.0)

    # Roofline
    hbm_ridge_boost = (peak_tflops_boost * 1000.0) / spec.peak_hbm_bw_gbs if spec.peak_hbm_bw_gbs else 0.0
    hbm_ridge_eff = (peak_tflops_eff * 1000.0) / spec.peak_hbm_bw_gbs if spec.peak_hbm_bw_gbs else 0.0
    hbm_roof_tflops_boost = (
        min(peak_tflops_boost, hbm_ai * spec.peak_hbm_bw_gbs / 1000.0) if hbm_ai > 0 else 0.0
    )
    hbm_roof_tflops_eff = (
        min(peak_tflops_eff, hbm_ai * spec.peak_hbm_bw_gbs / 1000.0) if hbm_ai > 0 else 0.0
    )
    roofline_eff_boost_pct = (
        100.0 * achieved_tflops / hbm_roof_tflops_boost if hbm_roof_tflops_boost > 0 else 0.0
    )
    roofline_eff_clock_pct = (
        100.0 * achieved_tflops / hbm_roof_tflops_eff if hbm_roof_tflops_eff > 0 else 0.0
    )

    # Bound Classification
    if total_flops == 0 or (mfma_total_flops == 0 and hbm_bw_gbs > 100):
        if hbm_sol_pct >= 45.0:
            bound_class = "Memory-Bound (HBM Bandwidth)"
            bound_badge = "memory"
        elif l2_sol_pct >= 40.0 or l1_sol_pct >= 40.0:
            bound_class = "Cache-Bound (L1/L2)"
            bound_badge = "cache"
        elif eff_dur_ns < 25000:
            bound_class = "Launch / Short-Kernel Bound"
            bound_badge = "latency"
        else:
            bound_class = "Memory-Latency / Store-Instruction Bound"
            bound_badge = "latency"
    elif hbm_ai > 0 and hbm_ai < hbm_ridge_eff * 0.85:
        if hbm_sol_pct >= 50.0:
            bound_class = "Memory-Bound (HBM Bandwidth)"
            bound_badge = "memory"
        else:
            bound_class = "Memory-Bound (Sub-Peak HBM / Latency)"
            bound_badge = "memory"
    else:
        if compute_sol_eff_pct >= 55.0 and clock_ratio_pct < 82.0:
            bound_class = "Compute + Power/Clock-Cap Bound"
            bound_badge = "power"
        elif compute_sol_eff_pct >= 60.0 or mfma_util_pct >= 60.0:
            bound_class = "Compute-Bound (Matrix Cores / MFMA)"
            bound_badge = "compute"
        elif hbm_sol_pct >= 50.0:
            bound_class = "Balanced Compute + HBM Bound"
            bound_badge = "balanced"
        elif max(compute_sol_eff_pct, hbm_sol_pct) < 35.0:
            bound_class = "Latency / Stall-Bound"
            bound_badge = "latency"
        else:
            bound_class = "Mixed Compute & Memory Latency Bound"
            bound_badge = "balanced"

    kernel_record: Dict[str, Any] = {
        "raw_name": raw_name,
        "short_name": short_name,
        "is_helper": helper,
        "calls": calls,
        "timing": {
            "median_us": round(eff_dur_ns / 1000.0, 2),
            "avg_us": round(avg_ns / 1000.0, 2),
            "min_us": round(min_ns / 1000.0, 2),
            "max_us": round(max_ns / 1000.0, 2),
            "total_ms": round(tot_ns / 1e6, 3),
            "pct_gpu_time": round(pct_gpu_time, 2),
            "pmc_median_us": round(pmc_dur_ns / 1000.0, 2),
        },
        "launch": {
            "grid_dims": trace_g["grid_dims"],
            "wg_dims": trace_g["wg_dims"],
            "grid_threads": trace_g["grid_threads"],
            "wg_threads": trace_g["wg_threads"],
            "grid_workgroups": trace_g["grid_workgroups"],
            "vgpr_count": trace_g["vgpr_count"],
            "agpr_count": trace_g["agpr_count"],
            "sgpr_count": trace_g["sgpr_count"],
            "lds_bytes": trace_g["lds_bytes"],
            "scratch_bytes": trace_g["scratch_bytes"],
            "sq_waves": round(sq_waves, 0),
        },
        "sol": {
            "bound_class": bound_class,
            "bound_badge": bound_badge,
            "compute_peak_pct": round(min(100.0, compute_sol_peak_pct), 2),
            "compute_eff_clock_pct": round(min(100.0, compute_sol_eff_pct), 2),
            "mfma_util_pct": round(min(100.0, mfma_util_pct), 2),
            "valu_busy_pct": round(min(100.0, valu_busy_pct), 2),
            "salu_busy_pct": round(min(100.0, salu_busy_pct), 2),
            "valu_active_threads_pct": round(min(100.0, valu_active_threads_pct), 2),
            "hbm_bw_pct": round(min(100.0, hbm_sol_pct), 2),
            "l2_bw_pct": round(min(100.0, l2_sol_pct), 2),
            "l1_bw_pct": round(min(100.0, l1_sol_pct), 2),
            "lds_bw_pct": round(min(100.0, lds_sol_pct), 2),
            "lds_util_pct": round(min(100.0, lds_util_pct), 2),
            "achieved_occ_pct": round(min(100.0, achieved_occ_pct), 2),
            "mean_occ_per_cu": round(mean_occ_per_cu, 2),
            "effective_clock_mhz": round(eff_clock_mhz, 1),
            "clock_ratio_pct": round(clock_ratio_pct, 1),
        },
        "compute": {
            "dominant_precision": dom_label,
            "dominant_dtype": dom_dtype,
            "achieved_tflops": round(achieved_tflops, 2),
            "mfma_tflops": round(mfma_tflops, 2),
            "peak_tflops_boost": round(peak_tflops_boost, 2),
            "peak_tflops_eff_clock": round(peak_tflops_eff, 2),
            "total_gflops": round(total_flops / 1e9, 3),
            "mfma_bf16_gflops": round(mfma_bf16_flops / 1e9, 3),
            "mfma_fp16_gflops": round(mfma_fp16_flops / 1e9, 3),
            "mfma_fp32_gflops": round(mfma_fp32_flops / 1e9, 3),
            "mfma_fp8_gflops": round(mfma_fp8_flops / 1e9, 3),
            "valu_fp32_gflops": round(valu_fp32_flops / 1e9, 3),
            "valu_int32_gops": round(valu_int32_ops / 1e9, 3),
            "cvt_insts": round(sq_cvt, 0),
            "inst_total": round(inst_total, 0),
            "inst_mix": inst_mix,
        },
        "roofline": {
            "achieved_tflops": round(achieved_tflops, 2),
            "hbm_ai": round(hbm_ai, 2),
            "l2_ai": round(l2_ai, 2),
            "l1_ai": round(l1_ai, 2),
            "lds_ai": round(lds_ai, 2),
            "hbm_ridge_boost": round(hbm_ridge_boost, 1),
            "hbm_ridge_eff": round(hbm_ridge_eff, 1),
            "hbm_roof_tflops_boost": round(hbm_roof_tflops_boost, 2),
            "hbm_roof_tflops_eff": round(hbm_roof_tflops_eff, 2),
            "roofline_eff_boost_pct": round(min(100.0, roofline_eff_boost_pct), 1),
            "roofline_eff_clock_pct": round(min(100.0, roofline_eff_clock_pct), 1),
            "hbm_byte_floor_us": round(
                (hbm_total_bytes / spec.peak_hbm_bw_gbs) / 1000.0, 2
            )
            if spec.peak_hbm_bw_gbs > 0
            else 0.0,
            "compute_floor_boost_us": round(
                (total_flops / (peak_tflops_boost * 1e12)) * 1e6, 2
            )
            if peak_tflops_boost > 0
            else 0.0,
            "compute_floor_eff_clock_us": round(
                (total_flops / (peak_tflops_eff * 1e12)) * 1e6, 2
            )
            if peak_tflops_eff > 0
            else 0.0,
        },
        "memory": {
            "hbm_read_mb": round(hbm_read_bytes / (1024 * 1024), 2),
            "hbm_write_mb": round(hbm_write_bytes / (1024 * 1024), 2),
            "hbm_total_mb": round(hbm_total_bytes / (1024 * 1024), 2),
            "hbm_read_bw_gbs": round(hbm_read_bw_gbs, 1),
            "hbm_write_bw_gbs": round(hbm_write_bw_gbs, 1),
            "hbm_bw_gbs": round(hbm_bw_gbs, 1),
            "hbm_sol_pct": round(min(100.0, hbm_sol_pct), 1),
            "l2_total_mb": round(l2_total_bytes / (1024 * 1024), 2),
            "l2_bw_gbs": round(l2_bw_gbs, 1),
            "l2_sol_pct": round(min(100.0, l2_sol_pct), 1),
            "l2_hit_rate_pct": round(l2_hit_rate_pct, 1),
            "l2_writebacks": round(c.get("TCC_WRITEBACK_sum", 0.0), 0),
            "l2_evicts": round(c.get("TCC_NORMAL_EVICT_sum", 0.0), 0),
            "l1_total_mb": round(l1_total_bytes / (1024 * 1024), 2),
            "l1_bw_gbs": round(l1_bw_gbs, 1),
            "l1_sol_pct": round(min(100.0, l1_sol_pct), 1),
            "l1_hit_rate_pct": round(l1_hit_rate_pct, 1),
            "lds_total_mb": round(lds_total_bytes / (1024 * 1024), 2),
            "lds_bw_gbs": round(lds_bw_gbs, 1),
            "lds_sol_pct": round(min(100.0, lds_sol_pct), 1),
            "lds_util_pct": round(lds_util_pct, 1),
            "lds_bank_conflict_pct": round(lds_bank_conflict_pct, 2),
            "tlb_hit_rate_pct": round(tlb_hit_rate_pct, 2),
            "coalesce_pct": round(coalesce_pct, 1) if coalesce_pct is not None else None,
            "bytes_per_lane_read": round(bytes_per_lane_read, 2) if bytes_per_lane_read is not None else None,
            "bytes_per_lane_write": round(bytes_per_lane_write, 2) if bytes_per_lane_write is not None else None,
            "ea_rd_32b": round(ea_rd_32b, 0),
            "ea_rd_64b": round(ea_rd_64b, 0),
            "ea_rd_128b": round(ea_rd_128b, 0),
            "ea_wr_32b": round(ea_wr_32b, 0),
            "ea_wr_64b": round(ea_wr_64b, 0),
            "ta_buffer_rd_wf": round(ta_buf_rd, 0),
            "ta_buffer_wr_wf": round(ta_buf_wr, 0),
            "ta_flat_rd_wf": round(ta_flat_rd, 0),
            "ta_flat_wr_wf": round(ta_flat_wr, 0),
        },
        "occupancy": occ_model,
        "stalls": {
            "mem_unit_stalled_pct": round(mem_unit_stalled_pct, 2),
            "wait_any_pct": round(min(100.0, wait_any_pct), 2),
            "wait_lds_pct": round(min(100.0, wait_lds_pct), 2),
            "ea_rd_dram_credit_stall_pct": round(ea_rd_stall_pct, 2),
            "ea_wr_dram_credit_stall_pct": round(ea_wr_stall_pct, 2),
            "ea_wr_any_stall_pct": round(ea_wr_any_stall_pct, 2),
            "lds_bank_conflict_pct": round(lds_bank_conflict_pct, 2),
            "vmem_latency_cyc": round(vmem_latency, 1),
            "lds_latency_cyc": round(lds_latency, 1),
            "smem_latency_cyc": round(smem_latency, 1),
            "ifetch_latency_cyc": round(ifetch_latency, 1),
            "tcp_pending_stall_cyc": round(c.get("TCP_PENDING_STALL_CYCLES_sum", 0.0), 0),
            "ta_addr_stalled_tc_cyc": round(c.get("TA_ADDR_STALLED_BY_TC_CYCLES_sum", 0.0), 0),
            "ta_data_stalled_tc_cyc": round(c.get("TA_DATA_STALLED_BY_TC_CYCLES_sum", 0.0), 0),
        },
        "raw_counters": {k: round(v, 4) for k, v in sorted(c.items())},
    }
    kernel_record["suggestions"] = generate_kernel_suggestions(spec, kernel_record)
    return kernel_record


def generate_kernel_suggestions(spec: ArchSpec, k: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Nsight-Compute-style rule engine producing concrete, evidence-backed optimization strategies."""
    sugs: List[Dict[str, Any]] = []
    sol = k["sol"]
    mem = k["memory"]
    comp = k["compute"]
    roof = k["roofline"]
    occ = k["occupancy"]
    st = k["stalls"]
    ln = k["launch"]
    dur_us = k["timing"]["median_us"]
    has_mfma = comp["mfma_tflops"] > 0.1

    if ln["scratch_bytes"] > 0:
        sugs.append(
            {
                "severity": "critical",
                "category": "Register Spilling",
                "title": f"Register Spill Detected ({ln['scratch_bytes']} B scratch/thread)",
                "impact": "High (15-50%+ potential speedup)",
                "evidence": [
                    f"Scratch = {ln['scratch_bytes']} B/thread",
                    f"VGPR = {ln['vgpr_count']}, AGPR = {ln['agpr_count']}",
                ],
                "analysis": (
                    "Private scratch memory spills route register accesses through L1/L2/HBM, "
                    "dramatically inflating VMEM latency and starving matrix/vector pipelines."
                ),
                "actions": [
                    "Reduce live accumulator/fragment tiles or narrow K-step prefetch depth to fit within the unified 512-register SIMD file.",
                    "Add `__launch_bounds__(BlockSize, MinWGsPerCU)` or inspect `llvm-objdump` / `-Rpass-analysis=regalloc` to locate spilled arrays.",
                    "Ensure temporary register arrays use compile-time constant indexing (`static_for`) so LLVM does not lower them to stack/scratch.",
                ],
            }
        )

    if sol["clock_ratio_pct"] < 88.0 and dur_us >= 50.0 and (sol["mfma_util_pct"] > 25.0 or sol["hbm_bw_pct"] > 20.0):
        headroom_pct = round((100.0 / max(1.0, sol["clock_ratio_pct"]) - 1.0) * 100.0, 1)
        sugs.append(
            {
                "severity": "high",
                "category": "Power & Clock Frequency",
                "title": f"GPU Clock Throttled to {sol['effective_clock_mhz']:.0f} MHz ({sol['clock_ratio_pct']:.1f}% of {spec.peak_clock_mhz:.0f} MHz Peak)",
                "impact": f"Hardware ceiling shift (~{headroom_pct:.0f}% gap between boost & capped roof)",
                "evidence": [
                    f"Effective Clock = {sol['effective_clock_mhz']:.0f} MHz / {spec.peak_clock_mhz:.0f} MHz",
                    f"Power Cap = {spec.power_cap_w:.0f} W",
                    f"Compute SOL @ Effective Clock = {sol['compute_eff_clock_pct']:.1f}% vs @ Boost = {sol['compute_peak_pct']:.1f}%",
                ],
                "analysis": (
                    "Simultaneous heavy MFMA matrix execution and wide HBM memory traffic push the GPU "
                    "against its socket power limit, reducing SCLK. Evaluate kernel efficiency against the "
                    "observed-clock roofline ceiling rather than the boost-clock ceiling."
                ),
                "actions": [
                    "Minimize redundant HBM/L2 traffic and avoid unnecessary VALU/LDS conversions to lower dynamic power per useful FLOP.",
                    "When overlapping epilogue global stores with next-tile MFMAs, measure whether concurrent stores drop SCLK enough to offset latency hiding.",
                    "Favor register-to-global direct stores and preshuffled B weights (`shuffle_b`) to cut dynamic LDS energy.",
                ],
            }
        )

    if not has_mfma and mem["hbm_total_mb"] >= 50.0:
        if mem["hbm_sol_pct"] < 55.0:
            extra_note = ""
            if mem["bytes_per_lane_write"] is not None and mem["bytes_per_lane_write"] < 4.5:
                extra_note = (
                    f" Effective write width is only {mem['bytes_per_lane_write']:.1f} B/lane "
                    f"({int(k['raw_counters'].get('SQ_INSTS_VMEM_WR', 0)):,} VMEM write waves), "
                    "indicating narrow scalar/2-byte stores that bottleneck issue rate even when coalesced."
                )
            headroom_x = round(dur_us / max(1.0, roof["hbm_byte_floor_us"]), 2) if roof["hbm_byte_floor_us"] > 0 else 1.0
            sugs.append(
                {
                    "severity": "critical" if mem["hbm_sol_pct"] < 35.0 else "high",
                    "category": "Memory Throughput & Fusion",
                    "title": f"Memory-Only Kernel Running at {mem['hbm_bw_gbs']:.0f} GB/s ({mem['hbm_sol_pct']:.1f}% of Peak HBM)",
                    "impact": f"Up to {headroom_x:.2f}x faster standalone, or 100% eliminated via producer fusion",
                    "evidence": [
                        f"HBM Traffic = {mem['hbm_total_mb']:.1f} MB (R: {mem['hbm_read_mb']:.1f} MB, W: {mem['hbm_write_mb']:.1f} MB)",
                        f"HBM BW = {mem['hbm_bw_gbs']:.0f} GB/s ({mem['hbm_sol_pct']:.1f}% peak)",
                        f"HBM Byte Floor = {roof['hbm_byte_floor_us']:.1f} us vs Actual {dur_us:.1f} us",
                    ],
                    "analysis": (
                        f"This kernel performs zero matrix math and moves {mem['hbm_total_mb']:.1f} MB across HBM."
                        + extra_note
                    ),
                    "actions": [
                        "Highest ROI: Fuse this layout/permute pass into the preceding GEMM epilogue (`GemmEPermuteKernel` or A-stationary direct store) to eliminate the entire intermediate HBM read + write.",
                        "If kept standalone, stage tiles through LDS with padded stride (avoiding 32-bank conflicts) to convert narrow 2B scalar stores into 16B `dwordx4` vectorized global stores.",
                        "Check L2 writeback/bypass hints (`nt`/`sc0`/`sc1`) so streaming writes do not pollute L2 cache lines needed by neighboring reads.",
                    ],
                }
            )
        else:
            sugs.append(
                {
                    "severity": "medium",
                    "category": "Kernel Fusion",
                    "title": f"Bandwidth-Saturated Memory Kernel ({mem['hbm_bw_gbs']:.0f} GB/s, {mem['hbm_sol_pct']:.1f}% HBM)",
                    "impact": "Eliminate entire launch & HBM round-trip by fusing with producer/consumer",
                    "evidence": [
                        f"HBM Traffic = {mem['hbm_total_mb']:.1f} MB",
                        f"HBM BW = {mem['hbm_bw_gbs']:.0f} GB/s",
                    ],
                    "analysis": "Kernel is near the HBM speed-of-light; further standalone tuning yields diminishing returns.",
                    "actions": [
                        "Fuse this memory-bound pass into the adjacent compute kernel epilogue/prologue so intermediate tensors stay in registers or LDS.",
                    ],
                }
            )

    if has_mfma:
        if sol["compute_eff_clock_pct"] < 65.0 or sol["mfma_util_pct"] < 55.0:
            gap_x = round(
                roof["hbm_roof_tflops_eff"] / max(0.1, comp["achieved_tflops"]), 2
            ) if roof["hbm_roof_tflops_eff"] > 0 else 1.0
            sugs.append(
                {
                    "severity": "high" if sol["compute_eff_clock_pct"] < 45.0 else "medium",
                    "category": "Compute / Matrix Core (MFMA)",
                    "title": (
                        f"MFMA Pipeline Underutilized: {comp['achieved_tflops']:.1f} TFLOPS "
                        f"({sol['compute_eff_clock_pct']:.1f}% of Observed-Clock Roof, MfmaUtil={sol['mfma_util_pct']:.1f}%)"
                    ),
                    "impact": f"Up to {gap_x:.2f}x headroom to observed-clock roofline ({roof['hbm_roof_tflops_eff']:.0f} TFLOPS)",
                    "evidence": [
                        f"Achieved = {comp['achieved_tflops']:.1f} TFLOPS ({comp['dominant_precision']})",
                        f"Compute Floor @ {sol['effective_clock_mhz']:.0f} MHz = {roof['compute_floor_eff_clock_us']:.1f} us vs {dur_us:.1f} us",
                        f"MfmaUtil = {sol['mfma_util_pct']:.1f}%, VALUBusy = {sol['valu_busy_pct']:.1f}%",
                    ],
                    "analysis": (
                        "Matrix units sit idle for a significant fraction of cycles waiting on operand loads, "
                        "barriers, epilogue stores, or non-MFMA address/conversion instructions."
                    ),
                    "actions": [
                        "Increase arithmetic intensity per workgroup tile (larger BMxBN or A-stationary reuse across N) so A/B loads amortize over more MFMAs.",
                        "Adopt weight preshuffle (`WeightPreshufflePipeline` / `shuffle_b_permuteN`) so B loads stream directly from L2 into MFMA registers without LDS round-trips.",
                        "Use software-pipelined prefetching (2 K-steps ahead, async `buffer_load_lds`) and interleave `s_waitcnt` + `sched_barrier` hints to hide VMEM/LDS latency under MFMAs.",
                        "Double-buffer FP32 accumulators to overlap BF16 conversion + epilogue global stores with the next tile's K-loop MFMAs.",
                    ],
                }
            )
        else:
            sugs.append(
                {
                    "severity": "info",
                    "category": "Compute / Matrix Core (MFMA)",
                    "title": f"Strong Matrix Core Utilization ({comp['achieved_tflops']:.1f} TFLOPS, {sol['compute_eff_clock_pct']:.1f}% of Observed-Clock Peak)",
                    "impact": f"Approaching hardware ceiling (Compute floor {roof['compute_floor_eff_clock_us']:.1f} us vs {dur_us:.1f} us)",
                    "evidence": [
                        f"Achieved = {comp['achieved_tflops']:.1f} TFLOPS",
                        f"MfmaUtil = {sol['mfma_util_pct']:.1f}%",
                        f"Roofline Eff @ Eff Clock = {roof['roofline_eff_clock_pct']:.1f}%",
                    ],
                    "analysis": "Matrix pipes are heavily saturated; remaining gains require cutting epilogue overhead, load/store stalls, or non-MFMA instruction issue conflicts.",
                    "actions": [
                        "Fine-tune `s_waitcnt` placement and MFMA/VMEM/DS instruction interleaving (`__builtin_amdgcn_sched_group_barrier`) for the remaining 5-15% gap.",
                        "Verify whether epilogue stores cause SCLK power throttling when overlapped with MFMAs.",
                    ],
                }
            )

    if has_mfma and roof["hbm_ai"] > 0 and roof["hbm_ai"] < roof["hbm_ridge_eff"]:
        sugs.append(
            {
                "severity": "high" if mem["hbm_sol_pct"] >= 35.0 else "medium",
                "category": "Roofline / Arithmetic Intensity",
                "title": f"Below HBM Ridge Point (AI = {roof['hbm_ai']:.1f} FLOP/B vs Ridge {roof['hbm_ridge_eff']:.1f} FLOP/B)",
                "impact": f"HBM byte floor is {roof['hbm_byte_floor_us']:.1f} us ({100.0 * roof['hbm_byte_floor_us'] / max(1.0, dur_us):.0f}% of runtime)",
                "evidence": [
                    f"HBM AI = {roof['hbm_ai']:.1f} FLOP/Byte",
                    f"HBM Traffic = {mem['hbm_total_mb']:.1f} MB ({mem['hbm_bw_gbs']:.0f} GB/s)",
                    f"L2 Hit Rate = {mem['l2_hit_rate_pct']:.1f}%",
                ],
                "analysis": (
                    "Operational intensity sits to the left of the HBM ridge point on the roofline chart, "
                    "so HBM traffic caps peak achievable TFLOPS."
                ),
                "actions": [
                    "Eliminate redundant HBM reads/writes via operator fusion (e.g. direct permuted epilogue store) and keeping stationary operands (A or B) in LDS/L2.",
                    "Use spatially local tile partitioning (XCD-aware swizzled grid order) to maximize L2 reuse across neighboring workgroups.",
                    "Consider lower-precision inputs (FP8/BF16) or compressed weight formats where model accuracy permits.",
                ],
            }
        )

    if mem["l2_total_mb"] > 10.0 and mem["l2_hit_rate_pct"] < 60.0 and has_mfma:
        sugs.append(
            {
                "severity": "medium",
                "category": "L2 Cache Locality",
                "title": f"Low L2 (TCC) Cache Hit Rate ({mem['l2_hit_rate_pct']:.1f}%)",
                "impact": "10-25% HBM traffic reduction & lower VMEM latency",
                "evidence": [
                    f"L2 Hit Rate = {mem['l2_hit_rate_pct']:.1f}%",
                    f"HBM Read = {mem['hbm_read_mb']:.1f} MB, Write = {mem['hbm_write_mb']:.1f} MB",
                    f"L2 Writebacks = {int(mem['l2_writebacks']):,}",
                ],
                "analysis": (
                    "Low L2 hit rate indicates poor cross-workgroup reuse of A/B tiles across XCDs "
                    "or streaming output stores evicting reusable input tiles."
                ),
                "actions": [
                    "Tune `GemmSpatiallyLocalTilePartitioner` (M0/N0 swizzle group size) and XCD workgroup remapping so co-scheduled CUs on the same XCD share B/A slices.",
                    "Use non-temporal / streaming store cache modifiers (`sc0`/`nt`) on output C/Y stores so epilogue writes do not evict hot weight tensors from L2.",
                ],
            }
        )

    if occ["theoretical_occupancy_pct"] <= 25.0 and dur_us >= 20.0:
        is_intentional_tile = has_mfma and sol["compute_eff_clock_pct"] >= 50.0
        sugs.append(
            {
                "severity": "info" if is_intentional_tile else "high",
                "category": "Occupancy & Register Budget",
                "title": (
                    f"Low Occupancy ({occ['theoretical_wg_per_cu']} WG/CU, "
                    f"{occ['theoretical_occupancy_pct']:.1f}% theoretical / {sol['achieved_occ_pct']:.1f}% achieved) — "
                    f"Limited by {occ['primary_limiter']}"
                ),
                "impact": (
                    "Expected tradeoff for large register-blocked GEMM tile"
                    if is_intentional_tile
                    else "High (2x occupancy unlocks latency hiding across waves)"
                ),
                "evidence": [
                    f"VGPR = {ln['vgpr_count']} + AGPR = {ln['agpr_count']} (Total {occ['vgpr_agpr_total']}/{spec.vgpr_per_simd})",
                    f"LDS = {ln['lds_bytes'] / 1024:.1f} KiB / {spec.lds_size_kb} KiB ({occ['lds_usage_pct_of_cu']:.1f}%)",
                    f"Primary Limiter = {occ['primary_limiter']}",
                ],
                "analysis": (
                    f"Each CU can only host {occ['theoretical_wg_per_cu']} concurrent workgroup(s) "
                    f"({occ['theoretical_waves_per_cu']}/{spec.max_waves_per_cu} waves). "
                    + (
                        "For register-heavy A-stationary/large-tile GEMMs, 1 WG/CU is deliberate when software pipelining hides latency internally; monitor VGPR headroom (near 512 cap) against compiler regressions."
                        if is_intentional_tile
                        else "At 1 WG/CU, VMEM/LDS stalls cannot be hidden by switching to another workgroup."
                    )
                ),
                "actions": [
                    f"To reach {occ['theoretical_wg_per_cu'] + 1} WG/CU, bring VGPR+AGPR below {spec.vgpr_per_simd // max(1, (occ['theoretical_wg_per_cu'] + 1) * max(1, occ['waves_per_wg'] // spec.simd_per_cu))} per thread and LDS below {spec.lds_size_kb // max(1, occ['theoretical_wg_per_cu'] + 1)} KiB/WG.",
                    "If staying at 1 WG/CU for maximum tile reuse, ensure at least 4-8 waves/WG and deep K-step prefetching hide all memory latency inside the single workgroup.",
                ],
            }
        )

    if st["lds_bank_conflict_pct"] >= 2.0:
        sugs.append(
            {
                "severity": "high" if st["lds_bank_conflict_pct"] >= 8.0 else "medium",
                "category": "LDS / Shared Memory",
                "title": f"LDS Bank Conflicts Detected ({st['lds_bank_conflict_pct']:.2f}% of GPU Time)",
                "impact": "5-20% speedup on LDS-intensive mainloops/epilogues",
                "evidence": [
                    f"LDSBankConflict = {st['lds_bank_conflict_pct']:.2f}%",
                    f"LdsUtil = {sol['lds_util_pct']:.1f}%, LdsLatency = {st['lds_latency_cyc']:.1f} cyc",
                ],
                "analysis": "Multiple lanes in a wavefront access different addresses mapped to the same 32-bank LDS column, serializing `ds_read`/`ds_write`.",
                "actions": [
                    "Apply XOR swizzling (`col ^ (row >> shift)`) or pad LDS inner stride by 4-8 elements (16-32 bytes) to break power-of-two bank strides.",
                    "Use `ds_read_b128` / `ds_write_b128` wide vector LDS instructions and consider direct register-to-global epilogue stores to bypass LDS completely.",
                ],
            }
        )

    if st["mem_unit_stalled_pct"] >= 15.0 or st["ea_wr_dram_credit_stall_pct"] >= 15.0 or st["ea_rd_dram_credit_stall_pct"] >= 15.0:
        sugs.append(
            {
                "severity": "high" if max(st["mem_unit_stalled_pct"], st["ea_wr_dram_credit_stall_pct"], st["ea_rd_dram_credit_stall_pct"]) >= 35.0 else "medium",
                "category": "Memory Stalls & Backpressure",
                "title": (
                    f"Memory Pipeline Backpressure (MemUnitStalled={st['mem_unit_stalled_pct']:.1f}%, "
                    f"DRAM Rd/Wr Credit Stalls={st['ea_rd_dram_credit_stall_pct']:.1f}%/{st['ea_wr_dram_credit_stall_pct']:.1f}%)"
                ),
                "impact": "10-25% reduction in memory stall bubbles",
                "evidence": [
                    f"MemUnitStalled = {st['mem_unit_stalled_pct']:.1f}%",
                    f"VmemLatency = {st['vmem_latency_cyc']:.0f} cyc",
                    f"EA Rd/Wr Credit Stall = {st['ea_rd_dram_credit_stall_pct']:.1f}% / {st['ea_wr_dram_credit_stall_pct']:.1f}%",
                ],
                "analysis": "Memory queues or DRAM channels are congested by bursty global loads/stores.",
                "actions": [
                    "Spread epilogue global stores across multiple K-loop iterations of the next tile instead of issuing a single synchronized burst at tile end.",
                    "Ensure 16-byte aligned buffer loads/stores (`buffer_load_dwordx4` / `buffer_store_dwordx4`) to minimize TA/TCP request count per byte.",
                    "Avoid `FLAT` instructions when pointer address space is known global (`buffer_*` / `global_*` cuts address-calculation & TA overhead).",
                ],
            }
        )

    if occ["tail_efficiency_pct"] < 85.0 and dur_us >= 20.0:
        sugs.append(
            {
                "severity": "medium",
                "category": "Grid & Wave Quantization",
                "title": f"Workgroup Wave Quantization Tail Effect ({occ['grid_waves']:.2f} waves, {occ['tail_efficiency_pct']:.1f}% Tail Efficiency)",
                "impact": f"Up to {round((100.0 / max(1.0, occ['tail_efficiency_pct']) - 1.0) * 100.0, 1):.1f}% speedup by eliminating idle CUs in final wave",
                "evidence": [
                    f"Grid Workgroups = {ln['grid_workgroups']:,}",
                    f"Max Concurrent WGs on {spec.cu_count} CUs = {occ['max_concurrent_wgs_gpu']:,}",
                    f"Grid Waves = {occ['grid_waves']:.2f}",
                ],
                "analysis": "The final wave of workgroups leaves a large fraction of CUs idle while tail workgroups finish.",
                "actions": [
                    "Consider Stream-K or Split-K work partitioning to distribute tiles evenly across all CUs.",
                    "Adjust tile dimensions (BM/BN) so total workgroups are close to an integer multiple of `CU_Count * WG_per_CU`.",
                ],
            }
        )

    if mem["tlb_hit_rate_pct"] < 98.0 and mem["hbm_total_mb"] > 10.0:
        sugs.append(
            {
                "severity": "medium",
                "category": "TLB / Address Translation",
                "title": f"Elevated UTCL1 TLB Miss Rate ({100.0 - mem['tlb_hit_rate_pct']:.2f}% misses)",
                "impact": "5-10% latency reduction on strided memory accesses",
                "evidence": [f"UTCL1 Hit Rate = {mem['tlb_hit_rate_pct']:.2f}%"],
                "analysis": "Strided accesses across large tensors (e.g. >1 GB permuted outputs) cause frequent page-table walks.",
                "actions": [
                    "Group neighboring tiles in memory order (e.g. t-major / head-local tile order) so concurrent waves touch fewer 2 MB pages simultaneously.",
                ],
            }
        )

    sev_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    sugs.sort(key=lambda x: sev_rank.get(x["severity"], 5))
    return sugs


def generate_pr_comparison_insights(
    spec: ArchSpec,
    kernels: List[Dict[str, Any]],
    bench_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Generate PR-level comparative insights across fused vs baseline / multiple kernel variants."""
    insights: List[Dict[str, Any]] = []
    prod = [k for k in kernels if not k["is_helper"]]
    if len(prod) < 2:
        return insights

    mfma_kernels = [k for k in prod if k["compute"]["mfma_tflops"] > 1.0]
    mem_kernels = [k for k in prod if k["compute"]["mfma_tflops"] <= 1.0 and k["memory"]["hbm_total_mb"] > 100.0]

    if mfma_kernels:
        best = min(mfma_kernels, key=lambda x: x["timing"]["median_us"])
        slowest_gemm = max(mfma_kernels, key=lambda x: x["timing"]["median_us"])
        if best["raw_name"] != slowest_gemm["raw_name"]:
            spd = slowest_gemm["timing"]["median_us"] / max(0.1, best["timing"]["median_us"])
            hbm_saved_mb = slowest_gemm["memory"]["hbm_total_mb"] - best["memory"]["hbm_total_mb"]
            insights.append(
                {
                    "severity": "info",
                    "category": "PR Kernel Comparison",
                    "title": f"Fastest Kernel: `{best['short_name']}` ({best['timing']['median_us']:.1f} us, {best['compute']['achieved_tflops']:.0f} TFLOPS)",
                    "impact": f"{spd:.2f}x faster than `{slowest_gemm['short_name']}` ({slowest_gemm['timing']['median_us']:.1f} us)",
                    "evidence": [
                        f"Best TFLOPS = {best['compute']['achieved_tflops']:.1f} vs {slowest_gemm['compute']['achieved_tflops']:.1f}",
                        f"HBM Traffic = {best['memory']['hbm_total_mb']:.0f} MB vs {slowest_gemm['memory']['hbm_total_mb']:.0f} MB ({hbm_saved_mb:+.0f} MB)",
                        f"Effective Clock = {best['sol']['effective_clock_mhz']:.0f} MHz vs {slowest_gemm['sol']['effective_clock_mhz']:.0f} MHz",
                    ],
                    "analysis": (
                        f"Comparing all {len(mfma_kernels)} compute kernels in this PR, `{best['short_name']}` reaches "
                        f"{best['roofline']['roofline_eff_clock_pct']:.1f}% of its observed-clock roofline ceiling "
                        f"(compute floor {best['roofline']['compute_floor_eff_clock_us']:.1f} us, HBM byte floor {best['roofline']['hbm_byte_floor_us']:.1f} us)."
                    ),
                    "actions": [
                        f"Remaining gap on `{best['short_name']}` is {best['timing']['median_us'] - max(best['roofline']['compute_floor_eff_clock_us'], best['roofline']['hbm_byte_floor_us']):.1f} us above its tighter physical floor.",
                        "Port the winning mainloop/epilogue optimizations (A-stationary LDS reuse, direct register stores, weight preshuffle) into the general library kernel path.",
                    ],
                }
            )

    if mem_kernels and mfma_kernels:
        perm = max(mem_kernels, key=lambda x: x["timing"]["median_us"])
        best_gemm = min(mfma_kernels, key=lambda x: x["timing"]["median_us"])
        total_unfused_mb = best_gemm["memory"]["hbm_total_mb"] + perm["memory"]["hbm_total_mb"]
        insights.append(
            {
                "severity": "high",
                "category": "Fusion Savings Analysis",
                "title": f"Fusing `{perm['short_name']}` Eliminates {perm['memory']['hbm_total_mb']:.0f} MB HBM Traffic & {perm['timing']['median_us']:.1f} us",
                "impact": f"Cuts total HBM traffic from ~{total_unfused_mb / 1024:.2f} GB to {best_gemm['memory']['hbm_total_mb'] / 1024:.2f} GB",
                "evidence": [
                    f"Standalone Permute Time = {perm['timing']['median_us']:.1f} us",
                    f"Permute HBM Traffic = {perm['memory']['hbm_total_mb']:.0f} MB @ {perm['memory']['hbm_bw_gbs']:.0f} GB/s ({perm['memory']['hbm_sol_pct']:.1f}% peak)",
                    f"Permute Effective Write Width = {perm['memory']['bytes_per_lane_write']} B/lane"
                    if perm["memory"]["bytes_per_lane_write"] is not None
                    else f"Permute VMEM Writes = {int(perm['raw_counters'].get('SQ_INSTS_VMEM_WR', 0)):,}",
                ],
                "analysis": (
                    "The unfused permute pass writes/reads the entire intermediate matrix across HBM with zero FLOPs. "
                    "Additionally, standalone `ElementWiseKernel` suffers from low HBM bandwidth utilization if it issues narrow 2-byte stores."
                ),
                "actions": [
                    "Use fused epilogue output views (`GemmEPermuteKernel`) wherever a GEMM feeds a layout transpose/permute.",
                    "For cases that cannot be fused, add an LDS-tiled 16-byte vectorized transpose/permute kernel to bring standalone permute close to the HBM copy ceiling.",
                ],
            }
        )

    return insights


def analyze_profile_manifest(
    manifest: Dict[str, Any],
    pr_meta: Optional[Dict[str, Any]] = None,
    run_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full end-to-end analysis transforming raw rocprofv3 outputs into the report data bundle."""
    agent_info = parse_agent_info_csv(manifest.get("trace_agent_info_csv"))
    hw_telemetry = manifest.get("hw_telemetry", {})
    spec = build_arch_spec(agent_info=agent_info, hw_telemetry=hw_telemetry)

    trace_groups = parse_kernel_trace_csv(manifest.get("trace_kernel_trace_csv"))
    pmc_groups = parse_pmc_csvs(manifest.get("pmc_passes", []))
    selected = _select_dominant_configs(trace_groups, pmc_groups)

    total_gpu_ns = sum(sum(tg["durations_ns"]) for _, tg, _ in selected)
    kernels = [
        _analyze_single_kernel(spec, tg, pg, total_gpu_ns)
        for _, tg, pg in selected
    ]

    bench_rows = parse_benchmark_stdout(manifest.get("clean_stdout", ""))
    pr_insights = generate_pr_comparison_insights(spec, kernels, bench_rows)
    all_counter_names = sorted(
        {cname for k in kernels for cname in k.get("raw_counters", {}).keys()}
    )

    return {
        "schema_version": "1.0",
        "pr": {
            "url": (pr_meta or {}).get("url", ""),
            "number": (pr_meta or {}).get("number"),
            "owner": (pr_meta or {}).get("owner", ""),
            "repo": (pr_meta or {}).get("repo", ""),
            "title": (pr_meta or {}).get("title", "Custom ROCm Kernel Analysis"),
            "head_ref": (pr_meta or {}).get("headRefName", ""),
            "head_sha": (pr_meta or {}).get("headRefOid", ""),
            "base_ref": (pr_meta or {}).get("baseRefName", ""),
            "state": (pr_meta or {}).get("state", ""),
            "author": ((pr_meta or {}).get("author") or {}).get("login", ""),
            "files": (pr_meta or {}).get("files", []),
        },
        "run_plan": run_plan or {},
        "cmd": manifest.get("cmd", []),
        "gpu": spec.to_dict(),
        "benchmark_summary": bench_rows,
        "clean_stdout": manifest.get("clean_stdout", ""),
        "pmc_passes_summary": [
            {
                "pass": p.get("pass"),
                "name": p.get("name"),
                "status": p.get("status"),
                "counter_count": len(p.get("counters", [])),
            }
            for p in manifest.get("pmc_passes", [])
        ],
        "all_counter_names": all_counter_names,
        "pr_insights": pr_insights,
        "kernels": kernels,
    }
