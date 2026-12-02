"""GPU architecture specifications, occupancy limiter model, and roofline ceilings."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ArchSpec:
    arch: str
    marketing_name: str
    cu_count: int
    simd_per_cu: int
    wave_size: int
    max_waves_per_simd: int
    max_waves_per_cu: int
    lds_size_kb: int
    peak_clock_mhz: float
    power_cap_w: float
    # Memory bandwidth ceilings at peak clock (GB/s)
    peak_hbm_bw_gbs: float
    peak_l2_bw_gbs: float
    peak_l1_bw_gbs: float
    peak_lds_bw_gbs: float
    # Compute ceilings per SIMD per cycle (FLOPs/cycle/SIMD)
    mfma_bf16_flops_per_simd_cyc: float
    mfma_fp16_flops_per_simd_cyc: float
    mfma_fp8_flops_per_simd_cyc: float
    mfma_fp32_flops_per_simd_cyc: float
    valu_fp32_flops_per_simd_cyc: float
    # Register file & workgroup limits
    unified_vgpr_agpr: bool
    vgpr_per_simd: int
    vgpr_granularity: int
    max_vgpr_per_thread: int
    sgpr_per_simd: int
    sgpr_granularity: int
    max_wg_per_cu: int
    max_threads_per_wg: int
    l2_cacheline_bytes: int = 128
    l1_cacheline_bytes: int = 128
    num_xcc: int = 1
    rocm_version: str = ""
    hostname: str = ""

    @property
    def total_simds(self) -> int:
        return self.cu_count * self.simd_per_cu

    def peak_tflops(self, dtype: str, clock_mhz: Optional[float] = None) -> float:
        clk_ghz = (clock_mhz if clock_mhz is not None else self.peak_clock_mhz) / 1000.0
        per_simd = {
            "bf16": self.mfma_bf16_flops_per_simd_cyc,
            "fp16": self.mfma_fp16_flops_per_simd_cyc,
            "fp8": self.mfma_fp8_flops_per_simd_cyc,
            "mfma_fp32": self.mfma_fp32_flops_per_simd_cyc,
            "valu_fp32": self.valu_fp32_flops_per_simd_cyc,
        }.get(dtype, self.mfma_bf16_flops_per_simd_cyc)
        return self.total_simds * per_simd * clk_ghz / 1000.0

    def bw_at_clock(self, level: str, clock_mhz: Optional[float] = None) -> float:
        if level == "hbm":
            return self.peak_hbm_bw_gbs
        ratio = (clock_mhz / self.peak_clock_mhz) if (clock_mhz and self.peak_clock_mhz > 0) else 1.0
        base = {
            "l2": self.peak_l2_bw_gbs,
            "l1": self.peak_l1_bw_gbs,
            "lds": self.peak_lds_bw_gbs,
        }.get(level, self.peak_hbm_bw_gbs)
        return base * ratio

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_simds"] = self.total_simds
        d["peak_mfma_bf16_tflops"] = round(self.peak_tflops("bf16"), 2)
        d["peak_mfma_fp16_tflops"] = round(self.peak_tflops("fp16"), 2)
        d["peak_mfma_fp8_tflops"] = round(self.peak_tflops("fp8"), 2)
        d["peak_mfma_fp32_tflops"] = round(self.peak_tflops("mfma_fp32"), 2)
        d["peak_valu_fp32_tflops"] = round(self.peak_tflops("valu_fp32"), 2)
        return d


# Known AMD GPU architecture defaults (overridden live by trace_agent_info.csv & amd-smi)
_ARCH_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "gfx950": {
        "marketing_name": "AMD Instinct MI355X",
        "cu_count": 256,
        "simd_per_cu": 4,
        "wave_size": 64,
        "max_waves_per_simd": 8,
        "max_waves_per_cu": 32,
        "lds_size_kb": 160,
        "peak_clock_mhz": 2400.0,
        "power_cap_w": 1400.0,
        "peak_hbm_bw_gbs": 8000.0,
        # 8 XCDs x 16 TCC channels x 64 B/cyc x 2.4 GHz = 19,661 GB/s
        "peak_l2_bw_gbs": 19660.0,
        # 256 CUs x 128 B/cyc x 2.4 GHz = 78,643 GB/s
        "peak_l1_bw_gbs": 78643.0,
        # 256 CUs x 32 banks x 4 B/cyc x 2.4 GHz = 78,643 GB/s
        "peak_lds_bw_gbs": 78643.0,
        # CDNA4: 16x16x32 BF16/FP16 MFMA = 16384 FLOPs / 16 cyc = 1024 FLOPs/cyc/SIMD -> 2516 TFLOPS @ 2.4 GHz
        "mfma_bf16_flops_per_simd_cyc": 1024.0,
        "mfma_fp16_flops_per_simd_cyc": 1024.0,
        "mfma_fp8_flops_per_simd_cyc": 2048.0,
        "mfma_fp32_flops_per_simd_cyc": 128.0,
        "valu_fp32_flops_per_simd_cyc": 64.0,
        "unified_vgpr_agpr": True,
        "vgpr_per_simd": 512,
        "vgpr_granularity": 8,
        "max_vgpr_per_thread": 256,
        "sgpr_per_simd": 800,
        "sgpr_granularity": 16,
        "max_wg_per_cu": 16,
        "max_threads_per_wg": 1024,
        "l2_cacheline_bytes": 128,
        "l1_cacheline_bytes": 128,
        "num_xcc": 8,
    },
    "gfx942": {
        "marketing_name": "AMD Instinct MI300X",
        "cu_count": 304,
        "simd_per_cu": 4,
        "wave_size": 64,
        "max_waves_per_simd": 8,
        "max_waves_per_cu": 32,
        "lds_size_kb": 64,
        "peak_clock_mhz": 2100.0,
        "power_cap_w": 750.0,
        "peak_hbm_bw_gbs": 5300.0,
        "peak_l2_bw_gbs": 17200.0,
        "peak_l1_bw_gbs": 81715.0,
        "peak_lds_bw_gbs": 81715.0,
        "mfma_bf16_flops_per_simd_cyc": 512.0,
        "mfma_fp16_flops_per_simd_cyc": 512.0,
        "mfma_fp8_flops_per_simd_cyc": 1024.0,
        "mfma_fp32_flops_per_simd_cyc": 64.0,
        "valu_fp32_flops_per_simd_cyc": 64.0,
        "unified_vgpr_agpr": True,
        "vgpr_per_simd": 512,
        "vgpr_granularity": 8,
        "max_vgpr_per_thread": 256,
        "sgpr_per_simd": 800,
        "sgpr_granularity": 16,
        "max_wg_per_cu": 16,
        "max_threads_per_wg": 1024,
        "l2_cacheline_bytes": 128,
        "l1_cacheline_bytes": 128,
        "num_xcc": 8,
    },
    "gfx90a": {
        "marketing_name": "AMD Instinct MI210/MI250X",
        "cu_count": 104,
        "simd_per_cu": 4,
        "wave_size": 64,
        "max_waves_per_simd": 8,
        "max_waves_per_cu": 32,
        "lds_size_kb": 64,
        "peak_clock_mhz": 1700.0,
        "power_cap_w": 300.0,
        "peak_hbm_bw_gbs": 1638.0,
        "peak_l2_bw_gbs": 4400.0,
        "peak_l1_bw_gbs": 22630.0,
        "peak_lds_bw_gbs": 22630.0,
        "mfma_bf16_flops_per_simd_cyc": 256.0,
        "mfma_fp16_flops_per_simd_cyc": 256.0,
        "mfma_fp8_flops_per_simd_cyc": 256.0,
        "mfma_fp32_flops_per_simd_cyc": 64.0,
        "valu_fp32_flops_per_simd_cyc": 64.0,
        "unified_vgpr_agpr": True,
        "vgpr_per_simd": 512,
        "vgpr_granularity": 8,
        "max_vgpr_per_thread": 256,
        "sgpr_per_simd": 800,
        "sgpr_granularity": 16,
        "max_wg_per_cu": 16,
        "max_threads_per_wg": 1024,
        "l2_cacheline_bytes": 64,
        "l1_cacheline_bytes": 64,
        "num_xcc": 1,
    },
    "gfx1250": {
        "marketing_name": "AMD gfx1250",
        "cu_count": 128,
        "simd_per_cu": 4,
        "wave_size": 32,
        "max_waves_per_simd": 16,
        "max_waves_per_cu": 64,
        "lds_size_kb": 320,
        "peak_clock_mhz": 2400.0,
        "power_cap_w": 1000.0,
        "peak_hbm_bw_gbs": 8000.0,
        "peak_l2_bw_gbs": 20000.0,
        "peak_l1_bw_gbs": 78000.0,
        "peak_lds_bw_gbs": 78000.0,
        "mfma_bf16_flops_per_simd_cyc": 1024.0,
        "mfma_fp16_flops_per_simd_cyc": 1024.0,
        "mfma_fp8_flops_per_simd_cyc": 2048.0,
        "mfma_fp32_flops_per_simd_cyc": 128.0,
        "valu_fp32_flops_per_simd_cyc": 64.0,
        "unified_vgpr_agpr": False,
        "vgpr_per_simd": 512,
        "vgpr_granularity": 8,
        "max_vgpr_per_thread": 512,
        "sgpr_per_simd": 800,
        "sgpr_granularity": 16,
        "max_wg_per_cu": 16,
        "max_threads_per_wg": 1024,
        "l2_cacheline_bytes": 128,
        "l1_cacheline_bytes": 128,
        "num_xcc": 4,
    },
}


def build_arch_spec(
    agent_info: Optional[Dict[str, Any]] = None,
    hw_telemetry: Optional[Dict[str, Any]] = None,
) -> ArchSpec:
    """Build an ArchSpec from live rocprofv3 agent_info + amd-smi telemetry + arch defaults."""
    agent_info = agent_info or {}
    hw_telemetry = hw_telemetry or {}

    raw_arch = str(agent_info.get("Name") or hw_telemetry.get("arch") or "gfx950").split(":")[0]
    base = dict(_ARCH_DEFAULTS.get(raw_arch, _ARCH_DEFAULTS["gfx950"]))

    if agent_info:
        if agent_info.get("Product_Name"):
            base["marketing_name"] = str(agent_info["Product_Name"])
        if agent_info.get("Cu_Count"):
            base["cu_count"] = int(agent_info["Cu_Count"])
        if agent_info.get("Simd_Per_Cu"):
            base["simd_per_cu"] = int(agent_info["Simd_Per_Cu"])
        if agent_info.get("Wave_Front_Size"):
            base["wave_size"] = int(agent_info["Wave_Front_Size"])
        if agent_info.get("Max_Waves_Per_Simd"):
            base["max_waves_per_simd"] = int(agent_info["Max_Waves_Per_Simd"])
        if agent_info.get("Max_Waves_Per_Cu"):
            base["max_waves_per_cu"] = int(agent_info["Max_Waves_Per_Cu"])
        if agent_info.get("Lds_Size_In_Kb"):
            base["lds_size_kb"] = int(agent_info["Lds_Size_In_Kb"])
        if agent_info.get("Max_Engine_Clk_Fcompute"):
            base["peak_clock_mhz"] = float(agent_info["Max_Engine_Clk_Fcompute"])
        if agent_info.get("Workgroup_Max_Size"):
            base["max_threads_per_wg"] = int(agent_info["Workgroup_Max_Size"])
        if agent_info.get("Num_Xcc"):
            base["num_xcc"] = int(agent_info["Num_Xcc"])

    if hw_telemetry:
        if hw_telemetry.get("market_name"):
            base["marketing_name"] = str(hw_telemetry["market_name"])
        if hw_telemetry.get("power_cap_w"):
            base["power_cap_w"] = float(hw_telemetry["power_cap_w"])
        if hw_telemetry.get("rocm_version"):
            base["rocm_version"] = str(hw_telemetry["rocm_version"])
        if hw_telemetry.get("hostname"):
            base["hostname"] = str(hw_telemetry["hostname"])

    # Recompute peak L1/LDS BW from live CU count & peak clock so MI350X vs MI355X vs MI300X match
    clk_ghz = base["peak_clock_mhz"] / 1000.0
    base["peak_l1_bw_gbs"] = round(base["cu_count"] * 128.0 * clk_ghz, 1)
    base["peak_lds_bw_gbs"] = round(base["cu_count"] * 128.0 * clk_ghz, 1)
    if raw_arch == "gfx950":
        # 128 TCC channels x 64 B/cycle x peak clock
        base["peak_l2_bw_gbs"] = round(128.0 * 64.0 * clk_ghz, 1)
        if "350" in base["marketing_name"]:
            base["power_cap_w"] = hw_telemetry.get("power_cap_w") or 1000.0

    return ArchSpec(arch=raw_arch, **base)


def compute_occupancy_limits(
    spec: ArchSpec,
    workgroup_size: int,
    vgpr_count: int,
    agpr_count: int,
    sgpr_count: int,
    lds_bytes: int,
    grid_workgroups: int,
) -> Dict[str, Any]:
    """Compute exact hardware occupancy limits per CU and identify the primary limiter."""
    wg_size = max(1, int(workgroup_size))
    waves_per_wg = max(1, math.ceil(wg_size / spec.wave_size))

    # 1. Workgroup / hardware wave slot limit
    max_wg_by_waves = spec.max_waves_per_cu // waves_per_wg
    max_wg_by_slots = min(spec.max_wg_per_cu, max_wg_by_waves)
    waves_by_wg_slots = max_wg_by_slots * waves_per_wg

    # 2. VGPR (+ AGPR unified on CDNA2/3/4) limit
    if spec.unified_vgpr_agpr:
        eff_vgpr = vgpr_count + agpr_count
    else:
        eff_vgpr = max(vgpr_count, agpr_count)
    if eff_vgpr > 0:
        aligned_vgpr = math.ceil(eff_vgpr / spec.vgpr_granularity) * spec.vgpr_granularity
        waves_per_simd_vgpr = min(spec.max_waves_per_simd, spec.vgpr_per_simd // aligned_vgpr)
    else:
        waves_per_simd_vgpr = spec.max_waves_per_simd
    # A workgroup distributes its waves across the 4 SIMDs of a CU
    max_waves_cu_vgpr = waves_per_simd_vgpr * spec.simd_per_cu
    max_wg_by_vgpr = max_waves_cu_vgpr // waves_per_wg
    waves_by_vgpr = max_wg_by_vgpr * waves_per_wg

    # 3. SGPR limit
    if sgpr_count > 0:
        aligned_sgpr = math.ceil(sgpr_count / spec.sgpr_granularity) * spec.sgpr_granularity
        waves_per_simd_sgpr = min(spec.max_waves_per_simd, spec.sgpr_per_simd // aligned_sgpr)
    else:
        waves_per_simd_sgpr = spec.max_waves_per_simd
    max_wg_by_sgpr = (waves_per_simd_sgpr * spec.simd_per_cu) // waves_per_wg
    waves_by_sgpr = max_wg_by_sgpr * waves_per_wg

    # 4. LDS limit
    lds_cu_bytes = spec.lds_size_kb * 1024
    if lds_bytes > 0:
        # LDS allocation granularity on CDNA is 512 bytes (or 1024 bytes on gfx950)
        aligned_lds = math.ceil(lds_bytes / 512) * 512
        max_wg_by_lds = min(spec.max_wg_per_cu, lds_cu_bytes // aligned_lds)
    else:
        max_wg_by_lds = spec.max_wg_per_cu
    waves_by_lds = min(spec.max_waves_per_cu, max_wg_by_lds * waves_per_wg)

    limiters = {
        "VGPR/AGPR": waves_by_vgpr,
        "LDS": waves_by_lds,
        "SGPR": waves_by_sgpr,
        "Workgroup/Wave Slots": waves_by_wg_slots,
    }
    theoretical_waves_per_cu = min(limiters.values())
    theoretical_wg_per_cu = max(0, theoretical_waves_per_cu // waves_per_wg)
    theoretical_occ_pct = (
        100.0 * theoretical_waves_per_cu / spec.max_waves_per_cu
        if spec.max_waves_per_cu > 0
        else 0.0
    )

    # Find all binding limiters
    binding = [k for k, v in limiters.items() if v == theoretical_waves_per_cu]
    if len(binding) == len(limiters):
        primary_limiter = "None (Max Hardware Occupancy)"
    else:
        primary_limiter = " + ".join(binding)

    # Wave quantization / tail effect across GPU CUs
    max_concurrent_wgs = max(1, theoretical_wg_per_cu * spec.cu_count)
    num_waves_of_wgs = grid_workgroups / max_concurrent_wgs if max_concurrent_wgs > 0 else 0.0
    full_waves = math.ceil(num_waves_of_wgs) if num_waves_of_wgs > 0 else 1
    tail_efficiency_pct = (
        100.0 * (num_waves_of_wgs / full_waves) if full_waves > 0 else 100.0
    )

    return {
        "waves_per_wg": waves_per_wg,
        "theoretical_waves_per_cu": theoretical_waves_per_cu,
        "theoretical_wg_per_cu": theoretical_wg_per_cu,
        "theoretical_occupancy_pct": round(theoretical_occ_pct, 2),
        "max_waves_per_cu": spec.max_waves_per_cu,
        "limits_waves_per_cu": limiters,
        "limits_wg_per_cu": {
            "VGPR/AGPR": max_wg_by_vgpr,
            "LDS": max_wg_by_lds,
            "SGPR": max_wg_by_sgpr,
            "Workgroup/Wave Slots": max_wg_by_slots,
        },
        "primary_limiter": primary_limiter,
        "vgpr_agpr_total": vgpr_count + agpr_count,
        "lds_usage_pct_of_cu": round(100.0 * lds_bytes / lds_cu_bytes, 1) if lds_cu_bytes else 0.0,
        "max_concurrent_wgs_gpu": max_concurrent_wgs,
        "grid_waves": round(num_waves_of_wgs, 2),
        "tail_efficiency_pct": round(tail_efficiency_pct, 1),
    }
