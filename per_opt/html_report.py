"""Generate a single self-contained, Nsight-Compute-style interactive HTML performance report."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


COUNTER_DESCRIPTIONS: Dict[str, str] = {
    "GRBM_COUNT": "Total GPU clock cycles during kernel dispatch",
    "GRBM_GUI_ACTIVE": "Active GPU graphics/compute engine clock cycles",
    "SQ_WAVES": "Total wavefronts launched across all CUs",
    "SQ_BUSY_CYCLES": "Total cycles any CU was active",
    "SQ_BUSY_CU_CYCLES": "Cumulative active cycles summed across all CUs",
    "SQ_WAVE_CYCLES": "Cumulative active wavefront-cycles across all waves",
    "OccupancyPercent": "Achieved GPU wavefront occupancy (% of hardware max)",
    "MeanOccupancyPerCU": "Average active wavefronts per compute unit",
    "VALUBusy": "% of active GPU time processing VALU instructions",
    "SALUBusy": "% of active GPU time processing SALU instructions",
    "VALUUtilization": "% of active vector lanes per VALU instruction",
    "MfmaUtil": "% of SIMD cycles executing MFMA matrix-core instructions",
    "SQ_INSTS_MFMA": "Total MFMA matrix-core instructions issued",
    "SQ_INSTS_VALU_MFMA_BF16": "BF16 MFMA instructions issued",
    "SQ_INSTS_VALU_MFMA_F16": "FP16 MFMA instructions issued",
    "SQ_INSTS_VALU_MFMA_F32": "FP32 MFMA instructions issued",
    "SQ_INSTS_VALU_MFMA_MOPS_BF16": "BF16 MFMA matrix-ops (x512 = FLOPs)",
    "SQ_INSTS_VALU_MFMA_MOPS_F16": "FP16 MFMA matrix-ops (x512 = FLOPs)",
    "SQ_INSTS_VALU_MFMA_MOPS_F32": "FP32 MFMA matrix-ops (x512 = FLOPs)",
    "SQ_INSTS_VALU_MFMA_MOPS_F8": "FP8 MFMA matrix-ops (x512 = FLOPs)",
    "SQ_INSTS_VALU": "Total vector ALU instructions issued (including MFMA)",
    "SQ_INSTS_SALU": "Total scalar ALU instructions issued",
    "SQ_INSTS_SMEM": "Total scalar memory instructions issued",
    "SQ_INSTS_VMEM_RD": "Vector memory global/buffer read instructions",
    "SQ_INSTS_VMEM_WR": "Vector memory global/buffer write instructions",
    "SQ_INSTS_FLAT": "FLAT address-space memory instructions",
    "SQ_INSTS_LDS": "Total LDS (shared memory) instructions",
    "SQ_INSTS_LDS_LOAD": "LDS read instructions",
    "SQ_INSTS_LDS_STORE": "LDS write instructions",
    "SQ_INSTS_BRANCH": "Branch instructions issued",
    "SQ_INSTS_SENDMSG": "SendMsg / barrier / synchronization instructions",
    "SQ_INSTS_VALU_CVT": "Vector format conversion instructions (e.g. FP32->BF16)",
    "SQ_INSTS_VALU_FMA_F32": "FP32 vector FMA instructions",
    "SQ_INSTS_VALU_ADD_F32": "FP32 vector ADD instructions",
    "SQ_INSTS_VALU_INT32": "INT32 vector ALU instructions",
    "SQ_INSTS_VALU_FMA_F16": "FP16 vector FMA instructions",
    "FETCH_SIZE": "Total kilobytes read from HBM (measured at TCC/EA0)",
    "WRITE_SIZE": "Total kilobytes written to HBM (measured at TCC/EA0)",
    "TCC_HIT_sum": "Total L2 (TCC) cache hits",
    "TCC_MISS_sum": "Total L2 (TCC) cache misses",
    "TCC_REQ_sum": "Total L2 (TCC) requests",
    "TCC_READ_sum": "Total L2 (TCC) read requests",
    "TCC_WRITE_sum": "Total L2 (TCC) write requests",
    "TCC_WRITEBACK_sum": "L2 dirty cacheline writebacks to HBM",
    "TCC_NORMAL_EVICT_sum": "Normal L2 cacheline evictions",
    "TCC_BUBBLE_sum": "TCC read bubbles (128B transactions)",
    "TCC_BUSY_avr": "Average busy cycles across TCC channels",
    "TCC_CYCLE_sum": "Total TCC cycles summed across channels",
    "TCC_EA0_RDREQ_sum": "Total HBM/EA0 read requests from L2",
    "TCC_EA0_RDREQ_32B_sum": "32-byte HBM/EA0 read requests",
    "TCC_EA0_RDREQ_64B_sum": "64-byte HBM/EA0 read requests",
    "TCC_EA0_RDREQ_128B_sum": "128-byte HBM/EA0 read requests",
    "TCC_EA0_WRREQ_sum": "Total HBM/EA0 write requests from L2",
    "TCC_EA0_WRREQ_64B_sum": "64-byte HBM/EA0 write requests",
    "TCC_EA0_RDREQ_DRAM_CREDIT_STALL_sum": "TCC cycles stalled waiting for DRAM read credits",
    "TCC_EA0_WRREQ_DRAM_CREDIT_STALL_sum": "TCC cycles stalled waiting for DRAM write credits",
    "TCC_EA0_WRREQ_STALL_sum": "Total TCC write request stall cycles",
    "TCC_EA0_RDREQ_LEVEL_sum": "Cumulative in-flight HBM read requests",
    "TCC_EA0_WRREQ_LEVEL_sum": "Cumulative in-flight HBM write requests",
    "TCP_TOTAL_ACCESSES_sum": "Total L1 vector cache (TCP) accesses",
    "TCP_TOTAL_CACHE_ACCESSES_sum": "Cacheable L1 (TCP) accesses",
    "TCP_TOTAL_READ_sum": "Total L1 (TCP) read requests",
    "TCP_TOTAL_WRITE_sum": "Total L1 (TCP) write requests",
    "TCP_TCC_READ_REQ_sum": "L1->L2 read requests (L1 read misses/uncached)",
    "TCP_TCC_WRITE_REQ_sum": "L1->L2 write requests",
    "TCP_UTCL1_REQUEST_sum": "Total L1 TLB (UTCL1) address translation requests",
    "TCP_UTCL1_TRANSLATION_HIT_sum": "UTCL1 TLB translation hits",
    "TCP_UTCL1_TRANSLATION_MISS_sum": "UTCL1 TLB translation misses",
    "TCP_PENDING_STALL_CYCLES_sum": "L1 (TCP) pending stall cycles",
    "TA_BUFFER_READ_WAVEFRONTS_sum": "Buffer read wavefronts processed by Texture Addresser",
    "TA_BUFFER_WRITE_WAVEFRONTS_sum": "Buffer write wavefronts processed by Texture Addresser",
    "TA_FLAT_READ_WAVEFRONTS_sum": "FLAT read wavefronts processed by TA",
    "TA_FLAT_WRITE_WAVEFRONTS_sum": "FLAT write wavefronts processed by TA",
    "TA_BUFFER_COALESCED_READ_CYCLES_sum": "Coalesced buffer read cycles issued by TA",
    "TA_BUFFER_COALESCED_WRITE_CYCLES_sum": "Coalesced buffer write cycles issued by TA",
    "TA_ADDR_STALLED_BY_TC_CYCLES_sum": "TA address path stalled by TC cycles",
    "TA_DATA_STALLED_BY_TC_CYCLES_sum": "TA data path stalled by TC cycles",
    "TD_LOAD_WAVEFRONT_sum": "Load wavefronts processed by Texture Data unit",
    "TD_STORE_WAVEFRONT_sum": "Store wavefronts processed by Texture Data unit",
    "TD_COALESCABLE_WAVEFRONT_sum": "Coalesceable memory wavefronts processed by TD",
    "LDSBankConflict": "% of GPU time LDS is stalled by bank conflicts",
    "LdsUtil": "% of active GPU time LDS banks are utilized",
    "VmemLatency": "Average vector memory (VMEM) instruction latency (cycles)",
    "LdsLatency": "Average LDS instruction latency (cycles)",
    "SmemLatency": "Average scalar memory (SMEM) latency (cycles)",
    "InstrFetchLatency": "Average instruction cache fetch latency (cycles)",
    "MemUnitStalled": "% of GPU time memory data unit is stalled",
    "SQ_WAIT_ANY": "Wavefront cycles waiting on any dependency (s_waitcnt / barrier)",
    "SQ_WAIT_INST_LDS": "Wavefront cycles waiting on LDS instructions",
}


def render_html_report(bundle: Dict[str, Any], output_path: Path) -> Path:
    """Render the complete self-contained HTML report and write to output_path."""
    enriched = dict(bundle)
    enriched["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    enriched["counter_descriptions"] = COUNTER_DESCRIPTIONS

    # Escape </script> defensively inside embedded JSON
    payload_json = json.dumps(enriched).replace("</", "<\\/")

    pr = bundle.get("pr", {})
    gpu = bundle.get("gpu", {})
    title_text = (
        f"per_opt · PR #{pr['number']} — {pr.get('title', '')}"
        if pr.get("number")
        else f"per_opt · {pr.get('title', 'ROCm Kernel Performance Report')}"
    )
    safe_title = html.escape(title_text)
    safe_gpu = html.escape(
        f"{gpu.get('marketing_name', 'AMD GPU')} ({gpu.get('arch', '')})"
    )

    html_doc = _HTML_TEMPLATE.replace("__PAGE_TITLE__", safe_title).replace(
        "__GPU_TITLE__", safe_gpu
    ).replace("__PAYLOAD_JSON__", payload_json)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__PAGE_TITLE__</title>
<style>
:root {
  --bg: #0b0f17;
  --bg-elev: #121826;
  --bg-card: #161e2e;
  --bg-hover: #1e293b;
  --border: #263248;
  --text: #e6edf7;
  --text-muted: #94a3b8;
  --text-dim: #64748b;
  --accent: #38bdf8;
  --accent-2: #818cf8;
  --green: #22c55e;
  --emerald: #10b981;
  --amber: #f59e0b;
  --orange: #fb923c;
  --red: #ef4444;
  --purple: #c084fc;
  --cyan: #06b6d4;
  --pink: #f472b6;
  --mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --shadow: 0 6px 24px rgba(0, 0, 0, 0.35);
}
[data-theme="light"] {
  --bg: #f4f6fa;
  --bg-elev: #ffffff;
  --bg-card: #ffffff;
  --bg-hover: #eef2f7;
  --border: #d8e1ec;
  --text: #0f172a;
  --text-muted: #475569;
  --text-dim: #64748b;
  --accent: #0284c7;
  --accent-2: #4f46e5;
  --green: #16a34a;
  --emerald: #059669;
  --amber: #d97706;
  --orange: #ea580c;
  --red: #dc2626;
  --purple: #9333ea;
  --cyan: #0891b2;
  --pink: #db2777;
  --shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 13.5px; line-height: 1.5; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.mono { font-family: var(--mono); }

/* Top App Chrome (Nsight Compute Style) */
.topbar {
  position: sticky; top: 0; z-index: 40;
  background: var(--bg-elev); border-bottom: 1px solid var(--border);
  padding: 10px 20px; display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
.logo {
  width: 34px; height: 34px; border-radius: 8px;
  background: linear-gradient(135deg, #0ea5e9, #6366f1);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; color: #fff; font-family: var(--mono); font-size: 13px; flex-shrink: 0;
}
.brand-meta { min-width: 0; }
.brand-title { font-size: 15px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 680px; }
.brand-sub { font-size: 11.5px; color: var(--text-muted); display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
  background: rgba(56, 189, 248, 0.14); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.3);
}
.pill.green { background: rgba(34, 197, 94, 0.14); color: var(--green); border-color: rgba(34, 197, 94, 0.32); }
.pill.amber { background: rgba(245, 158, 11, 0.14); color: var(--amber); border-color: rgba(245, 158, 11, 0.35); }
.pill.red { background: rgba(239, 68, 68, 0.15); color: var(--red); border-color: rgba(239, 68, 68, 0.35); }
.pill.purple { background: rgba(192, 132, 252, 0.15); color: var(--purple); border-color: rgba(192, 132, 252, 0.35); }
.pill.gray { background: rgba(148, 163, 184, 0.14); color: var(--text-muted); border-color: var(--border); }

.toolbar-actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.btn {
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  padding: 6px 11px; border-radius: 7px; font-size: 12px; font-weight: 600; cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.btn:hover { background: var(--bg-hover); border-color: var(--accent); }

/* Kernel Selector Strip */
.kernel-bar {
  background: var(--bg-elev); border-bottom: 1px solid var(--border);
  padding: 8px 20px; display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
}
.kernel-bar label { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); }
.kernel-select {
  flex: 1; min-width: 280px; max-width: 680px;
  background: var(--bg-card); color: var(--text); border: 1px solid var(--border);
  border-radius: 7px; padding: 6px 10px; font-size: 12.5px; font-family: var(--mono);
}
.toggle-label { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-muted); cursor: pointer; }

/* Navigation Tabs */
.nav-tabs {
  display: flex; gap: 4px; padding: 0 20px;
  background: var(--bg-elev); border-bottom: 1px solid var(--border); overflow-x: auto;
}
.tab-btn {
  background: transparent; border: none; border-bottom: 2px solid transparent;
  color: var(--text-muted); padding: 10px 10px; font-size: 12px; font-weight: 600;
  cursor: pointer; white-space: nowrap; transition: color 0.15s, border-color 0.15s;
}
.tab-btn:hover { color: var(--text); }
.tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }

/* Main Container */
.container { max-width: 1540px; margin: 0 auto; padding: 18px 20px 48px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

/* Grid & Cards */
.grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-bottom: 16px; }
@media (max-width: 1100px) { .grid-4 { grid-template-columns: repeat(2, 1fr); } .grid-3 { grid-template-columns: 1fr; } .grid-2 { grid-template-columns: 1fr; } }

.card {
  background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
  padding: 15px 17px; box-shadow: var(--shadow); margin-bottom: 16px;
}
.card-header { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
.card-title { font-size: 14px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
.card-sub { font-size: 11.5px; color: var(--text-muted); }

.kpi-card {
  background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; box-shadow: var(--shadow);
}
.kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); font-weight: 700; }
.kpi-val { font-size: 24px; font-weight: 800; font-family: var(--mono); margin: 4px 0 2px; }
.kpi-sub { font-size: 11.5px; color: var(--text-muted); }

/* Horizontal Bars (Nsight SOL) */
.bar-row { display: grid; grid-template-columns: 230px 1fr 90px; align-items: center; gap: 12px; margin-bottom: 9px; }
.bar-label { font-size: 12.5px; font-weight: 600; color: var(--text); }
.bar-track { height: 14px; background: rgba(148, 163, 184, 0.14); border-radius: 7px; overflow: hidden; position: relative; }
.bar-fill { height: 100%; border-radius: 7px; transition: width 0.35s ease; }
.bar-val { font-family: var(--mono); font-size: 12px; font-weight: 700; text-align: right; }

/* Tables */
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th {
  text-align: left; padding: 9px 10px; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--text-muted); border-bottom: 1px solid var(--border);
  background: rgba(148, 163, 184, 0.05); cursor: pointer; user-select: none; white-space: nowrap;
}
td { padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
tr.clickable { cursor: pointer; }
tr.clickable:hover td { background: var(--bg-hover); }
tr.selected-row td { background: rgba(56, 189, 248, 0.12); }
td.num, th.num { text-align: right; font-family: var(--mono); }

/* Bound Banner */
.bound-banner {
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  padding: 14px 18px; border-radius: 10px; margin-bottom: 16px;
  border: 1px solid var(--border); background: linear-gradient(90deg, rgba(56, 189, 248, 0.12), rgba(99, 102, 241, 0.08));
}
.bound-banner.memory { background: linear-gradient(90deg, rgba(245, 158, 11, 0.15), rgba(239, 68, 68, 0.08)); border-color: rgba(245, 158, 11, 0.4); }
.bound-banner.compute { background: linear-gradient(90deg, rgba(34, 197, 94, 0.15), rgba(6, 182, 212, 0.08)); border-color: rgba(34, 197, 94, 0.4); }
.bound-banner.power { background: linear-gradient(90deg, rgba(192, 132, 252, 0.18), rgba(245, 158, 11, 0.08)); border-color: rgba(192, 132, 252, 0.45); }
.bound-banner.latency { background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(245, 158, 11, 0.08)); border-color: rgba(239, 68, 68, 0.45); }

/* Strategy Cards */
.sug-card {
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: 9px; padding: 14px 16px; margin-bottom: 12px; background: var(--bg-elev);
}
.sug-card.critical { border-left-color: var(--red); }
.sug-card.high { border-left-color: var(--amber); }
.sug-card.medium { border-left-color: var(--accent); }
.sug-card.info { border-left-color: var(--green); }
.sug-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
.sug-title { font-weight: 700; font-size: 13.5px; }
.sug-evidence { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.ev-chip {
  font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 5px;
  background: rgba(148, 163, 184, 0.12); color: var(--text); border: 1px solid var(--border);
}
.sug-actions { margin: 8px 0 0; padding-left: 18px; }
.sug-actions li { margin-bottom: 4px; color: var(--text); }
code.inl { font-family: var(--mono); font-size: 11.5px; padding: 1px 5px; border-radius: 4px; background: rgba(148, 163, 184, 0.14); border: 1px solid var(--border); }

/* Interactive Roofline & Diagrams */
.svg-box { width: 100%; overflow-x: auto; position: relative; }
.tooltip {
  position: fixed; pointer-events: none; z-index: 100; display: none;
  background: rgba(11, 15, 23, 0.96); color: #f8fafc; border: 1px solid #38bdf8;
  border-radius: 8px; padding: 9px 12px; font-size: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);
  max-width: 340px;
}
.controls-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; }
.search-input {
  background: var(--bg-elev); color: var(--text); border: 1px solid var(--border);
  border-radius: 7px; padding: 6px 11px; font-size: 12.5px; min-width: 240px;
}
.filter-chip {
  padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  border: 1px solid var(--border); background: var(--bg-elev); color: var(--text-muted); cursor: pointer;
}
.filter-chip.active { background: var(--accent); color: #0b0f17; border-color: var(--accent); }
.pre-box {
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px; font-family: var(--mono); font-size: 11.5px; overflow-x: auto; max-height: 280px; white-space: pre;
}
.stacked-bar { display: flex; height: 26px; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); margin-bottom: 12px; }
.legend-row { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-bottom: 10px; }
.legend-dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; margin-right: 5px; }
.kv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 18px; }
.kv-item { display: flex; justify-content: space-between; border-bottom: 1px dashed var(--border); padding: 4px 0; }
.kv-k { color: var(--text-muted); font-size: 12px; }
.kv-v { font-family: var(--mono); font-weight: 700; font-size: 12.5px; }

@media print {
  .topbar, .kernel-bar, .nav-tabs, .toolbar-actions { position: static; }
  .tab-panel { display: block !important; page-break-inside: avoid; }
}
</style>
</head>
<body>
<div id="tooltip" class="tooltip"></div>

<header class="topbar">
  <div class="brand">
    <div class="logo">P·O</div>
    <div class="brand-meta">
      <div class="brand-title" id="header-title">__PAGE_TITLE__</div>
      <div class="brand-sub" id="header-sub">
        <span class="pill" id="gpu-pill">__GPU_TITLE__</span>
      </div>
    </div>
  </div>
  <div class="toolbar-actions">
    <button class="btn" id="btn-theme">Light / Dark</button>
    <button class="btn" id="btn-export-csv">Export Metrics CSV</button>
    <button class="btn" id="btn-export-json">Export JSON</button>
    <button class="btn" onclick="window.print()">Print</button>
  </div>
</header>

<div class="kernel-bar">
  <label for="kernel-select">Active Kernel</label>
  <select id="kernel-select" class="kernel-select"></select>
  <label class="toggle-label"><input type="checkbox" id="toggle-helpers" /> Show helper/verification kernels</label>
  <span id="kernel-quick-badges" style="display:flex;gap:6px;flex-wrap:wrap;"></span>
</div>

<nav class="nav-tabs" id="nav-tabs">
  <button class="tab-btn active" data-tab="overview">1. Overview &amp; PR Comparison</button>
  <button class="tab-btn" data-tab="sol">2. Speed of Light</button>
  <button class="tab-btn" data-tab="roofline">3. Hierarchical Roofline</button>
  <button class="tab-btn" data-tab="memory">4. Memory Hierarchy</button>
  <button class="tab-btn" data-tab="compute">5. Compute &amp; Inst Mix</button>
  <button class="tab-btn" data-tab="occupancy">6. Occupancy &amp; Stalls</button>
  <button class="tab-btn" data-tab="strategy">7. Optimization Strategy</button>
  <button class="tab-btn" data-tab="metrics">8. All rocprof Metrics</button>
</nav>

<main class="container">
  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="tab-panel active">
    <div class="grid-4" id="overview-kpis"></div>
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Clean Unprofiled Benchmark Results</div>
          <div class="card-sub">No profiler overhead (driver wall-clock median)</div>
        </div>
        <div id="bench-bars"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">GPU Hardware &amp; Profiling Session</div>
          <div class="card-sub" id="session-host"></div>
        </div>
        <div class="kv-grid" id="gpu-specs-grid"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="card-title">Profiled Kernels Comparison (Click any row to inspect)</div>
        <div class="card-sub">Steady-state median per dispatch on dominant benchmark grid</div>
      </div>
      <div class="table-wrap">
        <table id="overview-kernels-table">
          <thead>
            <tr>
              <th>Kernel</th>
              <th class="num">Calls</th>
              <th class="num">Median (us)</th>
              <th class="num">% GPU</th>
              <th class="num">TFLOPS</th>
              <th class="num">MFMA %</th>
              <th class="num">HBM BW (GB/s)</th>
              <th class="num">HBM (MB)</th>
              <th class="num">L2 Hit %</th>
              <th class="num">Occ %</th>
              <th class="num">Clock (MHz)</th>
              <th>Bottleneck Verdict</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card" id="pr-insights-card" style="display:none;">
      <div class="card-header">
        <div class="card-title">PR-Level Comparative Optimization Insights</div>
        <div class="card-sub">Cross-kernel fusion savings &amp; remaining roofline headroom</div>
      </div>
      <div id="pr-insights-list"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">PR Metadata &amp; Changed Files</div>
          <div class="card-sub" id="pr-files-count"></div>
        </div>
        <div id="pr-files-box"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Benchmark Driver Stdout</div>
          <div class="card-sub">Captured from clean unprofiled execution</div>
        </div>
        <div class="pre-box" id="clean-stdout-box"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: SPEED OF LIGHT -->
  <section id="tab-sol" class="tab-panel">
    <div id="sol-banner" class="bound-banner"></div>
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">GPU Speed-of-Light Throughput (% of Hardware Peak)</div>
          <div class="card-sub">Nsight-Compute equivalent compute &amp; memory utilization</div>
        </div>
        <div id="sol-bars"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Physical Time Floors vs Measured Kernel Latency</div>
          <div class="card-sub">Decomposing measured time against hardware limits</div>
        </div>
        <div id="sol-floors"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-header">
        <div class="card-title">Top Guided Performance Callouts for Active Kernel</div>
        <div class="card-sub">Automatically diagnosed from rocprofv3 hardware counters</div>
      </div>
      <div id="sol-top-sugs"></div>
    </div>
  </section>

  <!-- TAB 3: HIERARCHICAL ROOFLINE -->
  <section id="tab-roofline" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">Interactive Hierarchical Roofline Analysis</div>
        <div class="controls-row" style="margin:0;">
          <label class="toggle-label"><input type="checkbox" id="rf-overlay-all" checked /> Overlay all production kernels (HBM)</label>
          <label class="toggle-label"><input type="checkbox" id="rf-show-levels" checked /> Show L2 / L1 / LDS roofs</label>
          <label class="toggle-label"><input type="checkbox" id="rf-show-effclk" checked /> Show observed-clock roof</label>
          <label class="toggle-label"><input type="checkbox" id="rf-show-valu" /> Show VALU FP32 roof</label>
        </div>
      </div>
      <div class="svg-box" id="roofline-svg-wrap"></div>
    </div>
    <div class="card">
      <div class="card-header">
        <div class="card-title">Roofline Coordinates &amp; Ceiling Distance (Active Kernel)</div>
        <div class="card-sub">Operational intensity (FLOP/Byte) and ceiling efficiency across all memory tiers</div>
      </div>
      <div class="table-wrap"><table id="roofline-detail-table"></table></div>
    </div>
  </section>

  <!-- TAB 4: MEMORY HIERARCHY -->
  <section id="tab-memory" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">AMD CDNA Memory Hierarchy &amp; Cache Flow Diagram</div>
        <div class="card-sub">Live traffic, hit rates, and bandwidth from Wavefronts through LDS / L1 (TCP) / L2 (TCC) to HBM</div>
      </div>
      <div class="svg-box" id="mem-diagram-wrap"></div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">HBM (EA0) Read / Write &amp; Transaction Width Breakdown</div>
        </div>
        <div id="mem-ea-breakdown"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Cache Hit Rates, TLB &amp; Vector Coalescing Diagnostics</div>
        </div>
        <div class="kv-grid" id="mem-diag-grid"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: COMPUTE & INST MIX -->
  <section id="tab-compute" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Compute Throughput &amp; Precision Breakdown</div>
        </div>
        <div class="kv-grid" id="compute-kv"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">SQ Instruction Mix Distribution</div>
        </div>
        <div id="inst-mix-bar"></div>
        <div class="table-wrap"><table id="inst-mix-table"></table></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: OCCUPANCY & STALLS -->
  <section id="tab-occupancy" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Launch Configuration &amp; Hardware Resource Footprint</div>
        </div>
        <div class="kv-grid" id="launch-kv"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Occupancy Limiter Model (Max Waves / CU)</div>
          <div class="card-sub" id="occ-limiter-sub"></div>
        </div>
        <div id="occ-limiter-bars"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div class="card-title">Pipeline Stalls &amp; Backpressure Breakdown</div>
        </div>
        <div id="stalls-bars"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <div class="card-title">Subsystem Latencies (Cycles) &amp; Wave Quantization</div>
        </div>
        <div class="kv-grid" id="latency-kv"></div>
      </div>
    </div>
  </section>

  <!-- TAB 7: OPTIMIZATION STRATEGY -->
  <section id="tab-strategy" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">Actionable Optimization Strategy for Active Kernel</div>
        <div class="card-sub">Prioritized by severity &amp; hardware headroom</div>
      </div>
      <div id="strategy-kernel-list"></div>
    </div>
    <div class="card" id="strategy-pr-card" style="display:none;">
      <div class="card-header">
        <div class="card-title">PR-Level Architecture &amp; Fusion Strategy</div>
      </div>
      <div id="strategy-pr-list"></div>
    </div>
  </section>

  <!-- TAB 8: ALL ROCPROF METRICS -->
  <section id="tab-metrics" class="tab-panel">
    <div class="card">
      <div class="card-header">
        <div class="card-title">Complete rocprofv3 Performance Counters Explorer</div>
        <div class="controls-row" style="margin:0;">
          <input id="metric-search" class="search-input" type="text" placeholder="Filter counters (e.g. MFMA, TCC, LDS, STALL)..." />
          <label class="toggle-label"><input type="checkbox" id="metrics-compare-all" /> Compare all kernels side-by-side</label>
        </div>
      </div>
      <div class="controls-row" id="metric-cat-filters"></div>
      <div class="table-wrap"><table id="metrics-table"></table></div>
    </div>
  </section>
</main>

<script id="per-opt-data" type="application/json">__PAYLOAD_JSON__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("per-opt-data").textContent);
  const GPU = DATA.gpu || {};
  const PR = DATA.pr || {};
  const DESCS = DATA.counter_descriptions || {};
  const ALL_KERNELS = DATA.kernels || [];

  let showHelpers = false;
  let activeKernelIdx = 0;
  let activeMetricCat = "ALL";
  let activeTab = "overview";

  // Pick best default kernel: first non-helper kernel (or fastest MFMA kernel? largest GPU time non-helper)
  function visibleKernels() {
    const list = ALL_KERNELS.map((k, idx) => ({ k, idx }));
    return showHelpers ? list : list.filter(x => !x.k.is_helper);
  }
  const initVis = visibleKernels();
  if (initVis.length > 0) activeKernelIdx = initVis[0].idx;

  const fmt = (v, d = 1) => (v == null || Number.isNaN(v)) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const fmtInt = (v) => (v == null || Number.isNaN(v)) ? "—" : Math.round(Number(v)).toLocaleString();
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmtRich = (s) => esc(s).replace(/`([^`]+)`/g, '<code class="inl">$1</code>');

  function pctColor(p) {
    if (p >= 70) return "var(--green)";
    if (p >= 40) return "var(--accent)";
    if (p >= 20) return "var(--amber)";
    return "var(--red)";
  }
  function stallColor(p) {
    if (p >= 35) return "var(--red)";
    if (p >= 15) return "var(--amber)";
    if (p >= 5) return "var(--accent)";
    return "var(--green)";
  }
  function sevBadge(sev) {
    const cls = sev === "critical" ? "red" : (sev === "high" ? "amber" : (sev === "info" ? "green" : ""));
    return `<span class="pill ${cls}">${esc(sev.toUpperCase())}</span>`;
  }
  function boundPill(badge, label) {
    const cls = badge === "compute" ? "green" : (badge === "memory" ? "amber" : (badge === "power" ? "purple" : (badge === "latency" ? "red" : "")));
    return `<span class="pill ${cls}">${esc(label)}</span>`;
  }

  // Tooltip helper
  const tip = document.getElementById("tooltip");
  function showTip(evt, htmlContent) {
    tip.innerHTML = htmlContent;
    tip.style.display = "block";
    const x = Math.min(window.innerWidth - 360, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 180, evt.clientY + 14);
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tip.style.display = "none"; }

  // Header metadata
  function renderHeader() {
    const sub = document.getElementById("header-sub");
    const parts = [];
    parts.push(`<span class="pill">${esc(GPU.marketing_name || "AMD GPU")} · ${esc(GPU.arch || "")} · ${GPU.cu_count || "?"} CUs</span>`);
    if (GPU.rocm_version) parts.push(`<span class="pill green">ROCm ${esc(GPU.rocm_version)}</span>`);
    if (GPU.power_cap_w) parts.push(`<span class="pill purple">${fmtInt(GPU.power_cap_w)} W Cap</span>`);
    if (PR.url) parts.push(`<a href="${esc(PR.url)}" target="_blank" rel="noopener">PR #${esc(PR.number)} (${esc(PR.head_sha ? PR.head_sha.slice(0, 10) : "")})</a>`);
    if (DATA.generated_at) parts.push(`<span>Generated ${esc(DATA.generated_at)}</span>`);
    sub.innerHTML = parts.join(" ");
  }

  // Kernel selector dropdown
  function renderKernelSelector() {
    const sel = document.getElementById("kernel-select");
    const vis = visibleKernels();
    if (!vis.some(x => x.idx === activeKernelIdx) && vis.length > 0) {
      activeKernelIdx = vis[0].idx;
    }
    sel.innerHTML = vis.map(({ k, idx }) => {
      const tag = k.is_helper ? "[helper] " : "";
      const label = `${tag}${k.short_name} — ${fmt(k.timing.median_us, 1)} us | ${fmt(k.compute.achieved_tflops, 0)} TFLOPS | ${fmt(k.memory.hbm_bw_gbs, 0)} GB/s`;
      return `<option value="${idx}" ${idx === activeKernelIdx ? "selected" : ""}>${esc(label)}</option>`;
    }).join("");

    const k = ALL_KERNELS[activeKernelIdx];
    const badges = document.getElementById("kernel-quick-badges");
    if (k) {
      badges.innerHTML = [
        boundPill(k.sol.bound_badge, k.sol.bound_class),
        `<span class="pill gray">VGPR ${k.launch.vgpr_count} / AGPR ${k.launch.agpr_count}</span>`,
        `<span class="pill gray">LDS ${fmt(k.launch.lds_bytes / 1024, 1)} KiB</span>`,
        k.launch.scratch_bytes > 0 ? `<span class="pill red">Scratch ${k.launch.scratch_bytes} B!</span>` : `<span class="pill green">0 Scratch</span>`,
      ].join("");
    }
  }

  function renderSuggestionCards(list) {
    if (!list || !list.length) return `<div class="card-sub">No issues triggered for this kernel.</div>`;
    return list.map(s => `
      <div class="sug-card ${esc(s.severity)}">
        <div class="sug-head">
          <div class="sug-title">${sevBadge(s.severity)} <span style="margin-left:6px;">${fmtRich(s.title)}</span></div>
          <span class="pill gray">${esc(s.category)} · ${esc(s.impact)}</span>
        </div>
        <div class="sug-evidence">${(s.evidence || []).map(e => `<span class="ev-chip">${esc(e)}</span>`).join("")}</div>
        <div style="color:var(--text-muted);margin-bottom:4px;">${fmtRich(s.analysis)}</div>
        <ul class="sug-actions">${(s.actions || []).map(a => `<li>${fmtRich(a)}</li>`).join("")}</ul>
      </div>
    `).join("");
  }

  // TAB 1: Overview
  function renderOverview() {
    const prod = ALL_KERNELS.filter(k => !k.is_helper);
    const mfmaKs = prod.filter(k => k.compute.mfma_tflops > 1);
    const topTflops = prod.reduce((a, b) => Math.max(a, b.compute.achieved_tflops), 0);
    const topBw = prod.reduce((a, b) => Math.max(a, b.memory.hbm_bw_gbs), 0);
    const fastestMfma = mfmaKs.length ? mfmaKs.reduce((a, b) => a.timing.median_us < b.timing.median_us ? a : b) : prod[0];
    const okPasses = (DATA.pmc_passes_summary || []).filter(p => p.status === "ok").length;
    const totPasses = (DATA.pmc_passes_summary || []).length;

    document.getElementById("overview-kpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Fastest Compute Kernel</div>
        <div class="kpi-val" style="color:var(--green);">${fastestMfma ? fmt(fastestMfma.timing.median_us, 1) + " us" : "—"}</div>
        <div class="kpi-sub">${fastestMfma ? esc(fastestMfma.short_name) : "No kernels"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Peak Achieved Compute</div>
        <div class="kpi-val" style="color:var(--accent);">${fmt(topTflops, 1)} <span style="font-size:14px;">TFLOPS</span></div>
        <div class="kpi-sub">Boost Peak: ${fmt(GPU.peak_mfma_bf16_tflops, 0)} TFLOPS (BF16 MFMA)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Peak Achieved HBM BW</div>
        <div class="kpi-val" style="color:var(--amber);">${fmt(topBw, 0)} <span style="font-size:14px;">GB/s</span></div>
        <div class="kpi-sub">${fmt(100 * topBw / (GPU.peak_hbm_bw_gbs || 1), 1)}% of ${fmt(GPU.peak_hbm_bw_gbs / 1000, 1)} TB/s Peak</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">rocprofv3 Coverage</div>
        <div class="kpi-val" style="color:var(--purple);">${(DATA.all_counter_names || []).length} <span style="font-size:14px;">counters</span></div>
        <div class="kpi-sub">${okPasses}/${totPasses} PMC passes OK · ${prod.length} production kernels</div>
      </div>
    `;

    // Clean benchmark bars
    const bench = DATA.benchmark_summary || [];
    const benchDiv = document.getElementById("bench-bars");
    if (!bench.length) {
      benchDiv.innerHTML = `<div class="card-sub">No structured benchmark summary table detected in stdout. See Driver Stdout below.</div>`;
    } else {
      const maxUs = Math.max(...bench.map(b => b.median_us), 1);
      const minUs = Math.min(...bench.map(b => b.median_us));
      benchDiv.innerHTML = bench.map(b => {
        const pct = (100 * b.median_us / maxUs).toFixed(1);
        const col = b.median_us === minUs ? "var(--green)" : (b.speedup && b.speedup >= 1.5 ? "var(--accent)" : "var(--amber)");
        const sp = b.speedup ? ` (${b.speedup.toFixed(2)}x)` : "";
        return `
          <div class="bar-row" style="grid-template-columns: 230px 1fr 125px;">
            <div class="bar-label">${esc(b.path)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
            <div class="bar-val">${fmt(b.median_us, 1)} us${esc(sp)}</div>
          </div>`;
      }).join("");
    }

    // GPU specs
    document.getElementById("session-host").textContent = GPU.hostname || "";
    const specs = [
      ["Device", GPU.marketing_name || "—"],
      ["Architecture", GPU.arch || "—"],
      ["Compute Units", `${GPU.cu_count || "—"} (${GPU.total_simds || "—"} SIMDs)`],
      ["Peak Boost Clock", `${fmtInt(GPU.peak_clock_mhz)} MHz`],
      ["Socket Power Cap", GPU.power_cap_w ? `${fmtInt(GPU.power_cap_w)} W` : "—"],
      ["LDS per CU", `${GPU.lds_size_kb || "—"} KiB`],
      ["Peak HBM Bandwidth", `${fmt(GPU.peak_hbm_bw_gbs / 1000, 2)} TB/s`],
      ["Peak L2 Bandwidth", `${fmt(GPU.peak_l2_bw_gbs / 1000, 2)} TB/s`],
      ["Peak BF16/FP16 MFMA", `${fmt(GPU.peak_mfma_bf16_tflops, 0)} TFLOPS`],
      ["Peak FP8 MFMA", `${fmt(GPU.peak_mfma_fp8_tflops, 0)} TFLOPS`],
      ["Wavefront Size", `${GPU.wave_size || 64} lanes`],
      ["Max Waves / CU", `${GPU.max_waves_per_cu || 32}`],
    ];
    document.getElementById("gpu-specs-grid").innerHTML = specs.map(
      ([k, v]) => `<div class="kv-item"><span class="kv-k">${esc(k)}</span><span class="kv-v">${esc(v)}</span></div>`
    ).join("");

    // Kernels table
    const tbody = document.querySelector("#overview-kernels-table tbody");
    const vis = visibleKernels();
    tbody.innerHTML = vis.map(({ k, idx }) => `
      <tr class="clickable ${idx === activeKernelIdx ? "selected-row" : ""}" data-kidx="${idx}">
        <td><strong>${esc(k.short_name)}</strong>${k.is_helper ? ' <span class="pill gray">helper</span>' : ""}</td>
        <td class="num">${fmtInt(k.calls)}</td>
        <td class="num"><strong>${fmt(k.timing.median_us, 1)}</strong></td>
        <td class="num">${fmt(k.timing.pct_gpu_time, 1)}%</td>
        <td class="num">${k.compute.achieved_tflops > 0.1 ? fmt(k.compute.achieved_tflops, 1) : "—"}</td>
        <td class="num">${k.sol.mfma_util_pct > 0.1 ? fmt(k.sol.mfma_util_pct, 1) + "%" : "—"}</td>
        <td class="num">${fmt(k.memory.hbm_bw_gbs, 0)}</td>
        <td class="num">${fmt(k.memory.hbm_total_mb, 1)}</td>
        <td class="num">${fmt(k.memory.l2_hit_rate_pct, 1)}%</td>
        <td class="num">${fmt(k.sol.achieved_occ_pct, 1)}%</td>
        <td class="num">${fmt(k.sol.effective_clock_mhz, 0)}</td>
        <td>${boundPill(k.sol.bound_badge, k.sol.bound_class)}</td>
      </tr>
    `).join("");
    tbody.querySelectorAll("tr").forEach(tr => {
      tr.addEventListener("click", () => {
        activeKernelIdx = Number(tr.dataset.kidx);
        renderAll();
        switchTab("sol");
      });
    });

    // PR insights
    const prInsights = DATA.pr_insights || [];
    const prCard = document.getElementById("pr-insights-card");
    if (prInsights.length) {
      prCard.style.display = "block";
      document.getElementById("pr-insights-list").innerHTML = renderSuggestionCards(prInsights);
    } else {
      prCard.style.display = "none";
    }

    // PR files
    const files = PR.files || [];
    document.getElementById("pr-files-count").textContent = `${files.length} changed file(s) · Target: ${(DATA.run_plan || {}).target || "custom"}`;
    document.getElementById("pr-files-box").innerHTML = files.length
      ? `<div class="table-wrap" style="max-height:280px;overflow-y:auto;"><table><thead><tr><th>File</th><th class="num">+/-</th></tr></thead><tbody>${
          files.map(f => `<tr><td class="mono" style="font-size:11.5px;">${esc(f.path)}</td><td class="num"><span style="color:var(--green);">+${f.additions || 0}</span> / <span style="color:var(--red);">-${f.deletions || 0}</span></td></tr>`).join("")
        }</tbody></table></div>`
      : `<div class="card-sub">Profiled command: <span class="mono">${esc((DATA.cmd || []).join(" "))}</span></div>`;

    document.getElementById("clean-stdout-box").textContent = DATA.clean_stdout || "(no stdout captured)";
  }

  // TAB 2: Speed of Light
  function renderSOL() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    const s = k.sol, r = k.roofline, c = k.compute, m = k.memory;

    const banner = document.getElementById("sol-banner");
    banner.className = `bound-banner ${s.bound_badge}`;
    banner.innerHTML = `
      <div>
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.05em;color:var(--text-muted);font-weight:700;">Active Kernel Diagnosis</div>
        <div style="font-size:18px;font-weight:800;margin:2px 0;">${esc(k.short_name)}</div>
        <div class="mono" style="font-size:11px;color:var(--text-muted);word-break:break-all;max-width:920px;">${esc(k.raw_name)}</div>
      </div>
      <div style="text-align:right;">
        <div style="margin-bottom:6px;">${boundPill(s.bound_badge, s.bound_class)}</div>
        <div class="mono" style="font-size:15px;font-weight:800;">${fmt(k.timing.median_us, 1)} us · ${fmt(c.achieved_tflops, 1)} TFLOPS · ${fmt(m.hbm_bw_gbs, 0)} GB/s</div>
      </div>
    `;

    const solRows = [
      ["Compute SOL (Observed Clock)", s.compute_eff_clock_pct, `${fmt(c.achieved_tflops, 1)} / ${fmt(c.peak_tflops_eff_clock, 0)} TF`],
      ["Compute SOL (Boost Clock)", s.compute_peak_pct, `${fmt(c.achieved_tflops, 1)} / ${fmt(c.peak_tflops_boost, 0)} TF`],
      ["MFMA Matrix Pipe Utilization", s.mfma_util_pct, `${fmt(s.mfma_util_pct, 1)}%`],
      ["VALU Pipe Busy", s.valu_busy_pct, `${fmt(s.valu_busy_pct, 1)}%`],
      ["SALU Pipe Busy", s.salu_busy_pct, `${fmt(s.salu_busy_pct, 1)}%`],
      ["HBM Bandwidth SOL", s.hbm_bw_pct, `${fmt(m.hbm_bw_gbs, 0)} GB/s`],
      ["L2 (TCC) Bandwidth SOL", s.l2_bw_pct, `${fmt(m.l2_bw_gbs, 0)} GB/s`],
      ["L1 (TCP) Bandwidth SOL", s.l1_bw_pct, `${fmt(m.l1_bw_gbs, 0)} GB/s`],
      ["LDS Utilization", s.lds_util_pct, `${fmt(m.lds_bw_gbs, 0)} GB/s`],
      ["Achieved Occupancy", s.achieved_occ_pct, `${fmt(s.mean_occ_per_cu, 1)} / ${GPU.max_waves_per_cu || 32} w/CU`],
      ["Effective Clock vs Boost", s.clock_ratio_pct, `${fmt(s.effective_clock_mhz, 0)} / ${fmtInt(GPU.peak_clock_mhz)} MHz`],
    ];
    document.getElementById("sol-bars").innerHTML = solRows.map(([lbl, pct, val]) => `
      <div class="bar-row" style="grid-template-columns: 220px 1fr 135px;">
        <div class="bar-label">${esc(lbl)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, pct))}%;background:${pctColor(pct)};"></div></div>
        <div class="bar-val">${esc(val)}</div>
      </div>
    `).join("");

    // Physical time floors
    const maxF = Math.max(k.timing.median_us, r.hbm_byte_floor_us, r.compute_floor_eff_clock_us, r.compute_floor_boost_us, 1);
    const floorRows = [
      ["Measured Kernel Time (Median)", k.timing.median_us, "var(--accent)"],
      [`Compute Floor @ ${fmt(s.effective_clock_mhz, 0)} MHz`, r.compute_floor_eff_clock_us, "var(--green)"],
      [`Compute Floor @ ${fmtInt(GPU.peak_clock_mhz)} MHz Boost`, r.compute_floor_boost_us, "var(--emerald)"],
      [`HBM Byte Floor (${fmt(m.hbm_total_mb, 0)} MB @ ${fmt(GPU.peak_hbm_bw_gbs / 1000, 1)} TB/s)`, r.hbm_byte_floor_us, "var(--amber)"],
    ];
    const tighter = Math.max(r.compute_floor_eff_clock_us, r.hbm_byte_floor_us);
    const gapUs = Math.max(0, k.timing.median_us - tighter);
    document.getElementById("sol-floors").innerHTML = floorRows.map(([lbl, us, col]) => `
      <div class="bar-row" style="grid-template-columns: 270px 1fr 90px;">
        <div class="bar-label">${esc(lbl)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${(100 * us / maxF).toFixed(1)}%;background:${col};"></div></div>
        <div class="bar-val">${fmt(us, 1)} us</div>
      </div>
    `).join("") + `
      <div style="margin-top:14px;padding:10px 12px;border-radius:8px;background:rgba(148,163,184,0.08);border:1px solid var(--border);font-size:12.5px;">
        <strong>Roofline Headroom Summary:</strong> Tighter physical floor (max of observed-clock compute &amp; HBM byte floor) is
        <span class="mono"><strong>${fmt(tighter, 1)} us</strong></span>, leaving
        <span class="mono"><strong>${fmt(gapUs, 1)} us</strong></span> (${fmt(100 * gapUs / Math.max(1, k.timing.median_us), 1)}%) of non-overlapping latency, stall, epilogue, or cache-amplification overhead.
      </div>`;

    document.getElementById("sol-top-sugs").innerHTML = renderSuggestionCards((k.suggestions || []).slice(0, 3));
  }

  // TAB 3: Interactive SVG Hierarchical Roofline
  function renderRoofline() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    const overlayAll = document.getElementById("rf-overlay-all").checked;
    const showLevels = document.getElementById("rf-show-levels").checked;
    const showEffClk = document.getElementById("rf-show-effclk").checked;
    const showValu = document.getElementById("rf-show-valu").checked;

    const W = 1140, H = 470, padL = 74, padR = 300, padT = 32, padB = 56;
    const plotW = W - padL - padR, plotH = H - padT - padB;

    const minAI = 0.05, maxAI = 2000;
    const peakBF16 = GPU.peak_mfma_bf16_tflops || 2516;
    const peakFP32M = GPU.peak_mfma_fp32_tflops || 314;
    const peakVALU = GPU.peak_valu_fp32_tflops || 157;
    const effPeak = k.compute.peak_tflops_eff_clock || peakBF16;
    const minTF = 0.5, maxTF = Math.pow(10, Math.ceil(Math.log10(Math.max(peakBF16, 1000) * 1.4)));

    const xMap = (ai) => padL + ((Math.log10(Math.max(minAI, Math.min(maxAI, ai))) - Math.log10(minAI)) / (Math.log10(maxAI) - Math.log10(minAI))) * plotW;
    const yMap = (tf) => padT + plotH - ((Math.log10(Math.max(minTF, Math.min(maxTF, tf))) - Math.log10(minTF)) / (Math.log10(maxTF) - Math.log10(minTF))) * plotH;

    function roofPath(bwGbs, peakTf) {
      const bwTbs = bwGbs / 1000.0;
      const ridge = peakTf / bwTbs;
      const pts = [];
      const samples = [minAI, ridge * 0.25, ridge * 0.6, ridge, maxAI];
      for (const ai of samples) {
        if (ai < minAI || ai > maxAI) continue;
        const tf = Math.min(peakTf, ai * bwTbs);
        if (tf >= minTF * 0.8) pts.push(`${xMap(ai).toFixed(1)},${yMap(tf).toFixed(1)}`);
      }
      // ensure left edge point
      const yLeft = Math.min(peakTf, minAI * bwTbs);
      const leftAI = yLeft < minTF ? (minTF / bwTbs) : minAI;
      const out = [];
      if (leftAI <= ridge && leftAI <= maxAI) out.push(`${xMap(leftAI).toFixed(1)},${yMap(Math.min(peakTf, leftAI * bwTbs)).toFixed(1)}`);
      if (ridge >= minAI && ridge <= maxAI) out.push(`${xMap(ridge).toFixed(1)},${yMap(peakTf).toFixed(1)}`);
      out.push(`${xMap(maxAI).toFixed(1)},${yMap(peakTf).toFixed(1)}`);
      return out.join(" ");
    }

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block;margin:0 auto;">`;
    svg += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="var(--bg)" stroke="var(--border)" rx="4"/>`;

    // Grid lines
    for (const ax of [0.1, 1, 10, 100, 1000]) {
      const x = xMap(ax);
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="3,4" opacity="0.7"/>`;
      svg += `<text x="${x}" y="${padT + plotH + 20}" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">${ax}</text>`;
    }
    for (const ay of [1, 10, 100, 1000, 5000]) {
      if (ay > maxTF) continue;
      const y = yMap(ay);
      svg += `<line x1="${padL}" y1="${y}" x2="${padL + plotW}" y2="${y}" stroke="var(--border)" stroke-dasharray="3,4" opacity="0.7"/>`;
      svg += `<text x="${padL - 10}" y="${y + 4}" fill="var(--text-muted)" font-size="11" text-anchor="end" font-family="var(--mono)">${ay}</text>`;
    }

    // Axis titles
    svg += `<text x="${padL + plotW / 2}" y="${H - 12}" fill="var(--text)" font-size="12.5" font-weight="700" text-anchor="middle">Arithmetic Intensity (FLOPs / Byte)</text>`;
    svg += `<text x="20" y="${padT + plotH / 2}" fill="var(--text)" font-size="12.5" font-weight="700" text-anchor="middle" transform="rotate(-90 20 ${padT + plotH / 2})">Performance (TFLOPS)</text>`;

    // Ceilings
    const hbmBw = GPU.peak_hbm_bw_gbs || 8000;
    const l2Bw = GPU.peak_l2_bw_gbs || 19660;
    const l1Bw = GPU.peak_l1_bw_gbs || 78643;
    const ldsBw = GPU.peak_lds_bw_gbs || 78643;

    // Boost MFMA BF16 + HBM
    svg += `<polyline points="${roofPath(hbmBw, peakBF16)}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-dasharray="7,4"/>`;
    svg += `<text x="${xMap(maxAI) - 6}" y="${yMap(peakBF16) - 6}" fill="#38bdf8" font-size="11" font-family="var(--mono)" text-anchor="end">MFMA BF16 Boost (${fmt(peakBF16, 0)} TF @ ${fmtInt(GPU.peak_clock_mhz)} MHz)</text>`;

    if (showEffClk && effPeak < peakBF16 * 0.96) {
      svg += `<polyline points="${roofPath(hbmBw, effPeak)}" fill="none" stroke="#22c55e" stroke-width="2.6"/>`;
      svg += `<text x="${xMap(maxAI) - 6}" y="${yMap(effPeak) + 14}" fill="#22c55e" font-size="11" font-family="var(--mono)" text-anchor="end">Observed-Clock Roof (${fmt(effPeak, 0)} TF @ ${fmt(k.sol.effective_clock_mhz, 0)} MHz)</text>`;
    }

    if (showLevels) {
      svg += `<polyline points="${roofPath(l2Bw, peakBF16)}" fill="none" stroke="#818cf8" stroke-width="1.8" stroke-dasharray="5,4"/>`;
      svg += `<polyline points="${roofPath(l1Bw, peakBF16)}" fill="none" stroke="#c084fc" stroke-width="1.6" stroke-dasharray="2,4"/>`;
      svg += `<text x="${xMap(0.18)}" y="${yMap(0.18 * l1Bw / 1000) - 8}" fill="#c084fc" font-size="10.5" font-weight="700" font-family="var(--mono)">L1 / LDS ${fmt(l1Bw / 1000, 1)} TB/s</text>`;
      svg += `<text x="${xMap(0.75)}" y="${yMap(0.75 * l2Bw / 1000) - 8}" fill="#818cf8" font-size="10.5" font-weight="700" font-family="var(--mono)">L2 ${fmt(l2Bw / 1000, 1)} TB/s</text>`;
    }
    svg += `<text x="${xMap(2.6)}" y="${yMap(2.6 * hbmBw / 1000) + 18}" fill="#38bdf8" font-size="11" font-weight="700" font-family="var(--mono)">HBM ${fmt(hbmBw / 1000, 1)} TB/s</text>`;

    if (showValu) {
      svg += `<line x1="${padL}" y1="${yMap(peakVALU)}" x2="${padL + plotW}" y2="${yMap(peakVALU)}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="4,4"/>`;
      svg += `<text x="${xMap(maxAI) - 6}" y="${yMap(peakVALU) - 5}" fill="#f59e0b" font-size="10.5" font-family="var(--mono)" text-anchor="end">VALU FP32 Peak (${fmt(peakVALU, 0)} TF)</text>`;
    }

    // Ridge vertical marker
    const ridgeEff = (showEffClk ? effPeak : peakBF16) / (hbmBw / 1000.0);
    if (ridgeEff >= minAI && ridgeEff <= maxAI) {
      svg += `<line x1="${xMap(ridgeEff)}" y1="${yMap(showEffClk ? effPeak : peakBF16)}" x2="${xMap(ridgeEff)}" y2="${padT + plotH}" stroke="#94a3b8" stroke-dasharray="2,4" opacity="0.6"/>`;
      svg += `<text x="${xMap(ridgeEff) + 5}" y="${padT + plotH - 8}" fill="var(--text-muted)" font-size="10.5" font-family="var(--mono)">Ridge ${fmt(ridgeEff, 0)} FLOP/B</text>`;
    }

    // Plot points
    const palette = ["#22c55e", "#38bdf8", "#f59e0b", "#f472b6", "#c084fc", "#fb923c", "#14b8a6"];
    const ptsToDraw = [];

    if (overlayAll) {
      ALL_KERNELS.forEach((kk, idx) => {
        if (kk.is_helper && !showHelpers) return;
        if (kk.roofline.achieved_tflops >= minTF && kk.roofline.hbm_ai > 0) {
          ptsToDraw.push({
            x: xMap(kk.roofline.hbm_ai),
            y: yMap(kk.roofline.achieved_tflops),
            r: idx === activeKernelIdx ? 8 : 6,
            color: idx === activeKernelIdx ? "#22c55e" : palette[(idx + 1) % palette.length],
            label: kk.short_name,
            tier: "HBM",
            ai: kk.roofline.hbm_ai,
            tf: kk.roofline.achieved_tflops,
            eff: kk.roofline.roofline_eff_clock_pct,
            us: kk.timing.median_us,
            mb: kk.memory.hbm_total_mb,
            clk: kk.sol.effective_clock_mhz,
            active: idx === activeKernelIdx,
          });
        }
      });
    }

    // Selected kernel multi-tier points (L2, L1, LDS)
    if (k.roofline.achieved_tflops >= minTF) {
      const tiers = [
        { name: "HBM", ai: k.roofline.hbm_ai, col: "#22c55e" },
        { name: "L2", ai: k.roofline.l2_ai, col: "#818cf8" },
        { name: "L1", ai: k.roofline.l1_ai, col: "#c084fc" },
        { name: "LDS", ai: k.roofline.lds_ai, col: "#14b8a6" },
      ];
      const validTiers = tiers.filter(t => t.ai > 0 && (showLevels || t.name === "HBM"));
      // Horizontal connector linking active kernel's tiers
      if (validTiers.length >= 2) {
        const xs = validTiers.map(t => xMap(t.ai));
        svg += `<line x1="${Math.min(...xs)}" y1="${yMap(k.roofline.achieved_tflops)}" x2="${Math.max(...xs)}" y2="${yMap(k.roofline.achieved_tflops)}" stroke="#22c55e" stroke-width="1.5" stroke-dasharray="3,3" opacity="0.65"/>`;
      }
      validTiers.forEach(t => {
        if (t.name === "HBM" && overlayAll) return; // already plotted
        ptsToDraw.push({
          x: xMap(t.ai),
          y: yMap(k.roofline.achieved_tflops),
          r: t.name === "HBM" ? 8 : 5.5,
          color: t.col,
          label: `${k.short_name} (${t.name})`,
          tier: t.name,
          ai: t.ai,
          tf: k.roofline.achieved_tflops,
          eff: k.roofline.roofline_eff_clock_pct,
          us: k.timing.median_us,
          mb: t.name === "HBM" ? k.memory.hbm_total_mb : (t.name === "L2" ? k.memory.l2_total_mb : (t.name === "L1" ? k.memory.l1_total_mb : k.memory.lds_total_mb)),
          clk: k.sol.effective_clock_mhz,
          active: true,
        });
      });
    }

    let hbmNum = 0;
    const legendItems = [];
    ptsToDraw.forEach((p, i) => {
      const isHbm = p.tier === "HBM";
      if (isHbm) {
        hbmNum += 1;
        p.badgeNum = hbmNum;
        legendItems.push(p);
      }
      const rad = isHbm ? (p.active ? 10 : 8.5) : 5.5;
      svg += `<circle class="rf-dot" data-pidx="${i}" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${rad}" fill="${p.color}" stroke="#0b0f17" stroke-width="2" style="cursor:pointer;"/>`;
      if (isHbm) {
        svg += `<text x="${p.x.toFixed(1)}" y="${(p.y + 3.5).toFixed(1)}" fill="#0b0f17" font-size="10" font-weight="800" font-family="var(--mono)" text-anchor="middle" style="pointer-events:none;">${p.badgeNum}</text>`;
      } else {
        svg += `<text x="${p.x.toFixed(1)}" y="${(p.y - 10).toFixed(1)}" fill="${p.color}" font-size="10" font-weight="700" font-family="var(--mono)" text-anchor="middle">${esc(p.tier)}</text>`;
      }
    });

    // Clean right-hand legend panel (zero label overlap)
    const legX = padL + plotW + 18;
    const legW = padR - 28;
    svg += `<rect x="${legX}" y="${padT}" width="${legW}" height="${plotH}" rx="8" fill="var(--bg-elev)" stroke="var(--border)"/>`;
    svg += `<text x="${legX + 12}" y="${padT + 22}" fill="var(--text)" font-size="12" font-weight="800">Plotted Kernels (HBM Roofline)</text>`;
    svg += `<text x="${legX + 12}" y="${padT + 38}" fill="var(--text-muted)" font-size="10.5">Hover any marker for details</text>`;
    legendItems.forEach((p, idx) => {
      const y0 = padT + 64 + idx * 54;
      if (y0 + 36 > padT + plotH) return;
      const shortLbl = p.label.length > 31 ? p.label.slice(0, 29) + "…" : p.label;
      svg += `<circle cx="${legX + 20}" cy="${y0}" r="9" fill="${p.color}" stroke="#0b0f17" stroke-width="1.5"/>`;
      svg += `<text x="${legX + 20}" y="${y0 + 3.5}" fill="#0b0f17" font-size="10" font-weight="800" font-family="var(--mono)" text-anchor="middle">${p.badgeNum}</text>`;
      svg += `<text x="${legX + 36}" y="${y0 + 3}" fill="var(--text)" font-size="11.5" font-weight="${p.active ? 800 : 600}">${esc(shortLbl)}</text>`;
      svg += `<text x="${legX + 36}" y="${y0 + 19}" fill="var(--text-muted)" font-size="10.5" font-family="var(--mono)">${fmt(p.tf, 0)} TF · AI ${fmt(p.ai, 0)} · ${fmt(p.us, 0)} us</text>`;
    });

    if (!ptsToDraw.length) {
      svg += `<text x="${padL + plotW / 2}" y="${padT + plotH / 2}" fill="var(--text-muted)" font-size="13" text-anchor="middle">Active kernel has 0 compute FLOPs (pure memory/data-movement kernel — see Memory Hierarchy tab)</text>`;
    }
    svg += `</svg>`;
    const wrap = document.getElementById("roofline-svg-wrap");
    wrap.innerHTML = svg;

    wrap.querySelectorAll(".rf-dot").forEach(el => {
      const p = ptsToDraw[Number(el.dataset.pidx)];
      el.addEventListener("mousemove", evt => {
        showTip(evt, `
          <div style="font-weight:700;margin-bottom:4px;">${esc(p.label)}</div>
          <div class="mono">Tier: ${esc(p.tier)} · AI: ${fmt(p.ai, 2)} FLOP/B</div>
          <div class="mono">Achieved: ${fmt(p.tf, 1)} TFLOPS (${fmt(p.us, 1)} us)</div>
          <div class="mono">Traffic: ${fmt(p.mb, 1)} MB · Clock: ${fmt(p.clk, 0)} MHz</div>
          <div class="mono">HBM Roofline Eff (Obs Clk): ${fmt(p.eff, 1)}%</div>
        `);
      });
      el.addEventListener("mouseleave", hideTip);
    });

    // Roofline detail table
    const r = k.roofline, m = k.memory;
    const tiersTbl = [
      ["HBM (EA0)", r.hbm_ai, m.hbm_total_mb, m.hbm_bw_gbs, GPU.peak_hbm_bw_gbs, r.hbm_roof_tflops_eff, r.roofline_eff_clock_pct],
      ["L2 Cache (TCC)", r.l2_ai, m.l2_total_mb, m.l2_bw_gbs, GPU.peak_l2_bw_gbs, Math.min(k.compute.peak_tflops_eff_clock, r.l2_ai * (GPU.peak_l2_bw_gbs || 1) / 1000), null],
      ["L1 Cache (TCP)", r.l1_ai, m.l1_total_mb, m.l1_bw_gbs, GPU.peak_l1_bw_gbs, Math.min(k.compute.peak_tflops_eff_clock, r.l1_ai * (GPU.peak_l1_bw_gbs || 1) / 1000), null],
      ["LDS (Shared Mem)", r.lds_ai, m.lds_total_mb, m.lds_bw_gbs, GPU.peak_lds_bw_gbs, Math.min(k.compute.peak_tflops_eff_clock, r.lds_ai * (GPU.peak_lds_bw_gbs || 1) / 1000), null],
    ];
    document.getElementById("roofline-detail-table").innerHTML = `
      <thead><tr><th>Memory Tier</th><th class="num">AI (FLOP/B)</th><th class="num">Traffic (MB)</th><th class="num">Achieved BW (GB/s)</th><th class="num">Peak BW (GB/s)</th><th class="num">Ceiling @ Obs Clk (TF)</th><th class="num">% of Ceiling</th></tr></thead>
      <tbody>${tiersTbl.map(([t, ai, mb, bw, pk, ceil, eff]) => {
        const pct = eff != null ? eff : (ceil > 0 ? Math.min(100, 100 * r.achieved_tflops / ceil) : 0);
        return `<tr><td><strong>${esc(t)}</strong></td><td class="num">${fmt(ai, 2)}</td><td class="num">${fmt(mb, 1)}</td><td class="num">${fmt(bw, 0)}</td><td class="num">${fmt(pk, 0)}</td><td class="num">${fmt(ceil, 1)}</td><td class="num">${fmt(pct, 1)}%</td></tr>`;
      }).join("")}</tbody>
    `;
  }

  // TAB 4: Memory Hierarchy Flow Diagram
  function renderMemory() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    const m = k.memory, s = k.sol;

    const svg = `
    <svg viewBox="0 0 1080 270" width="100%" style="max-width:1080px;display:block;margin:0 auto;">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
        </marker>
      </defs>
      <!-- Box 1: Compute Units / Waves -->
      <rect x="16" y="34" width="205" height="200" rx="10" fill="var(--bg-elev)" stroke="#38bdf8" stroke-width="2"/>
      <text x="118" y="60" fill="var(--text)" font-size="13" font-weight="800" text-anchor="middle">Compute Units (${GPU.cu_count || 256})</text>
      <text x="118" y="84" fill="var(--text-muted)" font-size="11.5" text-anchor="middle" font-family="var(--mono)">${fmtInt(k.launch.grid_workgroups)} WGs · ${k.launch.wg_threads} thr/WG</text>
      <text x="118" y="108" fill="var(--accent)" font-size="12" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(k.compute.achieved_tflops, 1)} TFLOPS</text>
      <text x="118" y="132" fill="var(--text-muted)" font-size="11.5" text-anchor="middle" font-family="var(--mono)">VGPR ${k.launch.vgpr_count} | AGPR ${k.launch.agpr_count}</text>
      <text x="118" y="156" fill="var(--text-muted)" font-size="11.5" text-anchor="middle" font-family="var(--mono)">Occ: ${fmt(s.achieved_occ_pct, 1)}% (${fmt(s.mean_occ_per_cu, 1)} w/CU)</text>
      <text x="118" y="182" fill="var(--green)" font-size="11.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(s.effective_clock_mhz, 0)} MHz</text>
      <text x="118" y="210" fill="var(--text-dim)" font-size="10.5" text-anchor="middle">Kernel Execution Engine</text>

      <!-- Box 2A: LDS -->
      <rect x="285" y="18" width="215" height="106" rx="10" fill="var(--bg-elev)" stroke="#14b8a6" stroke-width="2"/>
      <text x="392" y="42" fill="#14b8a6" font-size="13" font-weight="800" text-anchor="middle">LDS (${GPU.lds_size_kb || 160} KiB/CU)</text>
      <text x="392" y="64" fill="var(--text)" font-size="12.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(m.lds_bw_gbs, 0)} GB/s (${fmt(m.lds_util_pct, 1)}% util)</text>
      <text x="392" y="84" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">Alloc: ${fmt(k.launch.lds_bytes / 1024, 1)} KiB/WG · Lat ${fmt(k.stalls.lds_latency_cyc, 0)} cyc</text>
      <text x="392" y="104" fill="${m.lds_bank_conflict_pct > 2 ? '#ef4444' : '#22c55e'}" font-size="11" font-weight="700" text-anchor="middle" font-family="var(--mono)">Bank Conflicts: ${fmt(m.lds_bank_conflict_pct, 2)}%</text>

      <!-- Box 2B: L1 TCP -->
      <rect x="285" y="142" width="215" height="108" rx="10" fill="var(--bg-elev)" stroke="#c084fc" stroke-width="2"/>
      <text x="392" y="166" fill="#c084fc" font-size="13" font-weight="800" text-anchor="middle">L1 Vector Cache (TCP)</text>
      <text x="392" y="188" fill="var(--text)" font-size="12.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(m.l1_bw_gbs, 0)} GB/s · ${fmt(m.l1_total_mb, 0)} MB</text>
      <text x="392" y="208" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">Hit Rate: ${fmt(m.l1_hit_rate_pct, 1)}% · TLB: ${fmt(m.tlb_hit_rate_pct, 1)}%</text>
      <text x="392" y="228" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">VMEM Latency: ${fmt(k.stalls.vmem_latency_cyc, 0)} cyc</text>

      <!-- Box 3: L2 TCC -->
      <rect x="556" y="72" width="234" height="138" rx="10" fill="var(--bg-elev)" stroke="#818cf8" stroke-width="2"/>
      <text x="673" y="98" fill="#818cf8" font-size="13" font-weight="800" text-anchor="middle">L2 Cache (TCC)</text>
      <text x="673" y="122" fill="var(--text)" font-size="13.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(m.l2_bw_gbs, 0)} GB/s (${fmt(m.l2_sol_pct, 1)}%)</text>
      <text x="673" y="144" fill="var(--text-muted)" font-size="11.5" text-anchor="middle" font-family="var(--mono)">Traffic: ${fmt(m.l2_total_mb, 0)} MB</text>
      <text x="673" y="166" fill="${m.l2_hit_rate_pct >= 60 ? '#22c55e' : '#f59e0b'}" font-size="12" font-weight="700" text-anchor="middle" font-family="var(--mono)">Hit Rate: ${fmt(m.l2_hit_rate_pct, 1)}%</text>
      <text x="673" y="188" fill="var(--text-muted)" font-size="10.5" text-anchor="middle" font-family="var(--mono)">Writebacks: ${fmtInt(m.l2_writebacks)}</text>

      <!-- Box 4: HBM EA0 -->
      <rect x="844" y="56" width="220" height="168" rx="10" fill="var(--bg-elev)" stroke="#f59e0b" stroke-width="2.4"/>
      <text x="954" y="82" fill="#f59e0b" font-size="13" font-weight="800" text-anchor="middle">HBM Memory (EA0)</text>
      <text x="954" y="108" fill="var(--text)" font-size="15" font-weight="800" text-anchor="middle" font-family="var(--mono)">${fmt(m.hbm_bw_gbs, 0)} GB/s</text>
      <text x="954" y="128" fill="var(--amber)" font-size="11.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">${fmt(m.hbm_sol_pct, 1)}% of ${fmt(GPU.peak_hbm_bw_gbs / 1000, 1)} TB/s</text>
      <text x="954" y="152" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">Read: ${fmt(m.hbm_read_mb, 1)} MB (${fmt(m.hbm_read_bw_gbs, 0)} GB/s)</text>
      <text x="954" y="172" fill="var(--text-muted)" font-size="11" text-anchor="middle" font-family="var(--mono)">Write: ${fmt(m.hbm_write_mb, 1)} MB (${fmt(m.hbm_write_bw_gbs, 0)} GB/s)</text>
      <text x="954" y="198" fill="var(--text)" font-size="11.5" font-weight="700" text-anchor="middle" font-family="var(--mono)">Total: ${fmt(m.hbm_total_mb, 1)} MB</text>

      <!-- Arrows -->
      <line x1="221" y1="78" x2="281" y2="70" stroke="#14b8a6" stroke-width="2.2" marker-end="url(#arr)" marker-start="url(#arr)"/>
      <line x1="221" y1="185" x2="281" y2="195" stroke="#c084fc" stroke-width="2.2" marker-end="url(#arr)" marker-start="url(#arr)"/>
      <line x1="500" y1="185" x2="552" y2="152" stroke="#818cf8" stroke-width="2.2" marker-end="url(#arr)" marker-start="url(#arr)"/>
      <line x1="790" y1="142" x2="840" y2="142" stroke="#f59e0b" stroke-width="2.6" marker-end="url(#arr)" marker-start="url(#arr)"/>
    </svg>`;
    document.getElementById("mem-diagram-wrap").innerHTML = svg;

    // EA breakdown
    const totMb = Math.max(0.001, m.hbm_total_mb);
    const rdPct = 100 * m.hbm_read_mb / totMb;
    const wrPct = 100 * m.hbm_write_mb / totMb;
    const rdReqs = m.ea_rd_32b + m.ea_rd_64b + m.ea_rd_128b;
    const wrReqs = m.ea_wr_32b + m.ea_wr_64b;
    document.getElementById("mem-ea-breakdown").innerHTML = `
      <div class="bar-row" style="grid-template-columns: 160px 1fr 140px;">
        <div class="bar-label">HBM Read Traffic</div>
        <div class="bar-track"><div class="bar-fill" style="width:${rdPct.toFixed(1)}%;background:var(--accent);"></div></div>
        <div class="bar-val">${fmt(m.hbm_read_mb, 1)} MB (${fmt(rdPct, 0)}%)</div>
      </div>
      <div class="bar-row" style="grid-template-columns: 160px 1fr 140px;">
        <div class="bar-label">HBM Write Traffic</div>
        <div class="bar-track"><div class="bar-fill" style="width:${wrPct.toFixed(1)}%;background:var(--amber);"></div></div>
        <div class="bar-val">${fmt(m.hbm_write_mb, 1)} MB (${fmt(wrPct, 0)}%)</div>
      </div>
      <div class="kv-grid" style="margin-top:12px;">
        <div class="kv-item"><span class="kv-k">EA Read 32B / 64B / 128B</span><span class="kv-v">${rdReqs > 0 ? `${fmt(100*m.ea_rd_32b/rdReqs,0)}% / ${fmt(100*m.ea_rd_64b/rdReqs,0)}% / ${fmt(100*m.ea_rd_128b/rdReqs,0)}%` : "—"}</span></div>
        <div class="kv-item"><span class="kv-k">EA Write 32B / 64B</span><span class="kv-v">${wrReqs > 0 ? `${fmt(100*m.ea_wr_32b/wrReqs,0)}% / ${fmt(100*m.ea_wr_64b/wrReqs,0)}%` : "—"}</span></div>
        <div class="kv-item"><span class="kv-k">TA Buffer Rd / Wr WFs</span><span class="kv-v">${fmtInt(m.ta_buffer_rd_wf)} / ${fmtInt(m.ta_buffer_wr_wf)}</span></div>
        <div class="kv-item"><span class="kv-k">TA FLAT Rd / Wr WFs</span><span class="kv-v">${fmtInt(m.ta_flat_rd_wf)} / ${fmtInt(m.ta_flat_wr_wf)}</span></div>
      </div>
    `;

    const diag = [
      ["L2 (TCC) Hit Rate", `${fmt(m.l2_hit_rate_pct, 1)}%`],
      ["L1 (TCP) Hit Rate", `${fmt(m.l1_hit_rate_pct, 1)}%`],
      ["UTCL1 TLB Hit Rate", `${fmt(m.tlb_hit_rate_pct, 2)}%`],
      ["TD Coalesceable Ratio", m.coalesce_pct != null ? `${fmt(m.coalesce_pct, 1)}%` : "—"],
      ["Eff. Read Width / Lane", m.bytes_per_lane_read != null ? `${fmt(m.bytes_per_lane_read, 2)} B/lane` : "—"],
      ["Eff. Write Width / Lane", m.bytes_per_lane_write != null ? `${fmt(m.bytes_per_lane_write, 2)} B/lane` : "—"],
      ["L2 Dirty Writebacks", fmtInt(m.l2_writebacks)],
      ["L2 Normal Evictions", fmtInt(m.l2_evicts)],
    ];
    document.getElementById("mem-diag-grid").innerHTML = diag.map(
      ([kk, vv]) => `<div class="kv-item"><span class="kv-k">${esc(kk)}</span><span class="kv-v">${esc(vv)}</span></div>`
    ).join("");
  }

  // TAB 5: Compute & Instruction Mix
  function renderCompute() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    const c = k.compute, s = k.sol;

    const rows = [
      ["Dominant Compute Unit", c.dominant_precision],
      ["Achieved Compute", `${fmt(c.achieved_tflops, 2)} TFLOPS`],
      ["MFMA Compute", `${fmt(c.mfma_tflops, 2)} TFLOPS`],
      ["Total Floating-Point Ops", `${fmt(c.total_gflops, 2)} GFLOP`],
      ["MFMA BF16 Ops", `${fmt(c.mfma_bf16_gflops, 2)} GFLOP`],
      ["MFMA FP16 Ops", `${fmt(c.mfma_fp16_gflops, 2)} GFLOP`],
      ["MFMA FP32 Ops", `${fmt(c.mfma_fp32_gflops, 2)} GFLOP`],
      ["MFMA FP8 Ops", `${fmt(c.mfma_fp8_gflops, 2)} GFLOP`],
      ["VALU FP32 Ops", `${fmt(c.valu_fp32_gflops, 3)} GFLOP`],
      ["VALU INT32 Ops", `${fmt(c.valu_int32_gops, 3)} GOPS`],
      ["VALU Active Thread Eff.", `${fmt(s.valu_active_threads_pct, 1)}%`],
      ["Format Convert Insts (CVT)", fmtInt(c.cvt_insts)],
    ];
    document.getElementById("compute-kv").innerHTML = rows.map(
      ([kk, vv]) => `<div class="kv-item"><span class="kv-k">${esc(kk)}</span><span class="kv-v">${esc(vv)}</span></div>`
    ).join("");

    const colors = {
      "MFMA": "#22c55e", "VALU (non-MFMA)": "#38bdf8", "SALU": "#818cf8",
      "VMEM Read": "#f59e0b", "VMEM Write": "#ef4444", "FLAT": "#fb923c",
      "SMEM": "#c084fc", "LDS": "#14b8a6", "Branch": "#94a3b8", "SendMsg/Barrier": "#f472b6"
    };
    const mix = c.inst_mix || [];
    document.getElementById("inst-mix-bar").innerHTML = mix.length ? `
      <div class="stacked-bar">${mix.map(x => `<div title="${esc(x.category)}: ${x.pct}%" style="width:${x.pct}%;background:${colors[x.category] || '#64748b'};"></div>`).join("")}</div>
      <div class="legend-row">${mix.map(x => `<span><span class="legend-dot" style="background:${colors[x.category] || '#64748b'};"></span>${esc(x.category)} (${fmt(x.pct, 1)}%)</span>`).join("")}</div>
    ` : `<div class="card-sub">No instruction counters collected.</div>`;

    document.getElementById("inst-mix-table").innerHTML = `
      <thead><tr><th>Instruction Class</th><th class="num">Wave Instructions</th><th class="num">Share (%)</th></tr></thead>
      <tbody>${mix.map(x => `<tr><td><span class="legend-dot" style="background:${colors[x.category] || '#64748b'};"></span>${esc(x.category)}</td><td class="num">${fmtInt(x.count)}</td><td class="num">${fmt(x.pct, 2)}%</td></tr>`).join("")}</tbody>
    `;
  }

  // TAB 6: Occupancy & Stalls
  function renderOccupancy() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    const ln = k.launch, occ = k.occupancy, st = k.stalls, s = k.sol;

    const lrows = [
      ["Grid Dimensions (Threads)", `${ln.grid_dims.join(" × ")}`],
      ["Workgroup Size (Threads)", `${ln.wg_dims.join(" × ")} (${ln.wg_threads})`],
      ["Total Workgroups", fmtInt(ln.grid_workgroups)],
      ["Waves per Workgroup", `${occ.waves_per_wg}`],
      ["VGPRs / Thread", `${ln.vgpr_count}`],
      ["AGPRs / Thread", `${ln.agpr_count}`],
      ["Combined VGPR+AGPR", `${occ.vgpr_agpr_total} / ${GPU.vgpr_per_simd || 512}`],
      ["SGPRs / Wave", `${ln.sgpr_count}`],
      ["LDS / Workgroup", `${fmt(ln.lds_bytes / 1024, 1)} KiB (${occ.lds_usage_pct_of_cu}% of CU)`],
      ["Scratch / Thread", `${ln.scratch_bytes} B`],
      ["Theoretical Occupancy", `${occ.theoretical_occupancy_pct}% (${occ.theoretical_wg_per_cu} WG/CU)`],
      ["Achieved Occupancy", `${fmt(s.achieved_occ_pct, 1)}% (${fmt(s.mean_occ_per_cu, 1)} w/CU)`],
    ];
    document.getElementById("launch-kv").innerHTML = lrows.map(
      ([kk, vv]) => `<div class="kv-item"><span class="kv-k">${esc(kk)}</span><span class="kv-v">${esc(vv)}</span></div>`
    ).join("");

    document.getElementById("occ-limiter-sub").textContent = `Primary Limiter: ${occ.primary_limiter}`;
    const maxW = occ.max_waves_per_cu || 32;
    const lims = occ.limits_waves_per_cu || {};
    const limWgs = occ.limits_wg_per_cu || {};
    document.getElementById("occ-limiter-bars").innerHTML = Object.entries(lims).map(([name, waves]) => {
      const isBinding = waves === occ.theoretical_waves_per_cu;
      const pct = 100 * waves / maxW;
      return `
        <div class="bar-row" style="grid-template-columns: 185px 1fr 145px;">
          <div class="bar-label">${esc(name)} ${isBinding ? '<span class="pill amber">LIMIT</span>' : ""}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${isBinding ? 'var(--amber)' : 'var(--accent)'};"></div></div>
          <div class="bar-val">${waves}/${maxW} w (${limWgs[name]} WG)</div>
        </div>`;
    }).join("") + `
      <div class="bar-row" style="grid-template-columns: 185px 1fr 145px;margin-top:12px;padding-top:10px;border-top:1px solid var(--border);">
        <div class="bar-label"><strong>Measured Achieved</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${s.achieved_occ_pct}%;background:var(--green);"></div></div>
        <div class="bar-val">${fmt(s.mean_occ_per_cu, 1)}/${maxW} w (${fmt(s.achieved_occ_pct, 1)}%)</div>
      </div>`;

    const stallRows = [
      ["Wave Wait (Any s_waitcnt/barrier)", st.wait_any_pct],
      ["Wave Wait (LDS)", st.wait_lds_pct],
      ["Memory Data Unit Stalled", st.mem_unit_stalled_pct],
      ["EA DRAM Read Credit Stall", st.ea_rd_dram_credit_stall_pct],
      ["EA DRAM Write Credit Stall", st.ea_wr_dram_credit_stall_pct],
      ["EA Write Any Stall", st.ea_wr_any_stall_pct],
      ["LDS Bank Conflict Stall", st.lds_bank_conflict_pct],
    ];
    document.getElementById("stalls-bars").innerHTML = stallRows.map(([lbl, pct]) => `
      <div class="bar-row" style="grid-template-columns: 230px 1fr 75px;">
        <div class="bar-label">${esc(lbl)}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pct).toFixed(1)}%;background:${stallColor(pct)};"></div></div>
        <div class="bar-val">${fmt(pct, 2)}%</div>
      </div>
    `).join("");

    const latRows = [
      ["VMEM Average Latency", `${fmt(st.vmem_latency_cyc, 1)} cyc`],
      ["LDS Average Latency", `${fmt(st.lds_latency_cyc, 1)} cyc`],
      ["SMEM Average Latency", `${fmt(st.smem_latency_cyc, 1)} cyc`],
      ["Instruction Fetch Latency", `${fmt(st.ifetch_latency_cyc, 1)} cyc`],
      ["Max Concurrent WGs (GPU)", fmtInt(occ.max_concurrent_wgs_gpu)],
      ["Grid Waves (WGs / Concurrent)", `${fmt(occ.grid_waves, 2)} waves`],
      ["Wave Quantization Tail Eff.", `${fmt(occ.tail_efficiency_pct, 1)}%`],
      ["TCP Pending Stall Cycles", fmtInt(st.tcp_pending_stall_cyc)],
    ];
    document.getElementById("latency-kv").innerHTML = latRows.map(
      ([kk, vv]) => `<div class="kv-item"><span class="kv-k">${esc(kk)}</span><span class="kv-v">${esc(vv)}</span></div>`
    ).join("");
  }

  // TAB 7: Optimization Strategy
  function renderStrategy() {
    const k = ALL_KERNELS[activeKernelIdx];
    if (!k) return;
    document.getElementById("strategy-kernel-list").innerHTML = renderSuggestionCards(k.suggestions || []);
    const prIns = DATA.pr_insights || [];
    const card = document.getElementById("strategy-pr-card");
    if (prIns.length) {
      card.style.display = "block";
      document.getElementById("strategy-pr-list").innerHTML = renderSuggestionCards(prIns);
    } else {
      card.style.display = "none";
    }
  }

  // TAB 8: All rocprof Metrics Explorer
  function counterCat(name) {
    if (name.startsWith("TCC_")) return "TCC (L2/HBM)";
    if (name.startsWith("TCP_")) return "TCP (L1/TLB)";
    if (name.startsWith("TA_") || name.startsWith("TD_")) return "TA/TD";
    if (name.includes("LDS") || name.includes("Lds")) return "LDS";
    if (name.startsWith("SQ_")) return "SQ (Compute)";
    if (name.startsWith("GRBM_")) return "GRBM (Clocks)";
    return "Derived";
  }

  function renderMetrics() {
    const cats = ["ALL", "Derived", "SQ (Compute)", "TCC (L2/HBM)", "TCP (L1/TLB)", "TA/TD", "LDS", "GRBM (Clocks)"];
    const catDiv = document.getElementById("metric-cat-filters");
    catDiv.innerHTML = cats.map(c => `<button class="filter-chip ${c === activeMetricCat ? "active" : ""}" data-cat="${esc(c)}">${esc(c)}</button>`).join("");
    catDiv.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        activeMetricCat = btn.dataset.cat;
        renderMetrics();
      });
    });

    const q = (document.getElementById("metric-search").value || "").trim().toLowerCase();
    const compareAll = document.getElementById("metrics-compare-all").checked;
    const names = (DATA.all_counter_names || []).filter(n => {
      if (activeMetricCat !== "ALL" && counterCat(n) !== activeMetricCat) return false;
      if (q && !n.toLowerCase().includes(q) && !(DESCS[n] || "").toLowerCase().includes(q)) return false;
      return true;
    });

    const tbl = document.getElementById("metrics-table");
    if (compareAll) {
      const vis = visibleKernels();
      tbl.innerHTML = `
        <thead><tr><th>Counter</th><th>Block</th>${vis.map(({ k }) => `<th class="num">${esc(k.short_name)}</th>`).join("")}</tr></thead>
        <tbody>${names.map(n => `
          <tr>
            <td class="mono" style="font-weight:600;">${esc(n)}</td>
            <td><span class="pill gray">${esc(counterCat(n))}</span></td>
            ${vis.map(({ k }) => `<td class="num">${k.raw_counters[n] != null ? fmt(k.raw_counters[n], 2) : "—"}</td>`).join("")}
          </tr>
        `).join("")}</tbody>
      `;
    } else {
      const k = ALL_KERNELS[activeKernelIdx];
      const rc = k ? k.raw_counters : {};
      tbl.innerHTML = `
        <thead><tr><th>Counter Name</th><th>Subsystem</th><th class="num">Median Value / Dispatch</th><th>Description</th></tr></thead>
        <tbody>${names.map(n => `
          <tr>
            <td class="mono" style="font-weight:600;">${esc(n)}</td>
            <td><span class="pill gray">${esc(counterCat(n))}</span></td>
            <td class="num"><strong>${rc[n] != null ? fmt(rc[n], 3) : "—"}</strong></td>
            <td style="color:var(--text-muted);">${esc(DESCS[n] || "")}</td>
          </tr>
        `).join("")}</tbody>
      `;
    }
  }

  function switchTab(tabId) {
    activeTab = tabId;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + tabId));
  }

  function renderAll() {
    renderHeader();
    renderKernelSelector();
    renderOverview();
    renderSOL();
    renderRoofline();
    renderMemory();
    renderCompute();
    renderOccupancy();
    renderStrategy();
    renderMetrics();
  }

  // Event wiring
  document.querySelectorAll(".tab-btn").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.getElementById("kernel-select").addEventListener("change", e => {
    activeKernelIdx = Number(e.target.value);
    renderAll();
  });
  document.getElementById("toggle-helpers").addEventListener("change", e => {
    showHelpers = e.target.checked;
    renderAll();
  });
  ["rf-overlay-all", "rf-show-levels", "rf-show-effclk", "rf-show-valu"].forEach(id => {
    document.getElementById(id).addEventListener("change", renderRoofline);
  });
  document.getElementById("metric-search").addEventListener("input", renderMetrics);
  document.getElementById("metrics-compare-all").addEventListener("change", renderMetrics);

  document.getElementById("btn-theme").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `per_opt_${PR.number ? "pr" + PR.number : "report"}.json`;
    a.click();
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    const ctrs = DATA.all_counter_names || [];
    const header = ["Kernel", "Median_us", "TFLOPS", "HBM_BW_GBs", "HBM_MB", "L2_Hit_Pct", "Occ_Pct", "Clock_MHz", "Bound", ...ctrs];
    const lines = [header.join(",")];
    ALL_KERNELS.forEach(k => {
      const row = [
        `"${k.short_name.replace(/"/g, '""')}"`,
        k.timing.median_us, k.compute.achieved_tflops, k.memory.hbm_bw_gbs,
        k.memory.hbm_total_mb, k.memory.l2_hit_rate_pct, k.sol.achieved_occ_pct,
        k.sol.effective_clock_mhz, `"${k.sol.bound_class}"`,
        ...ctrs.map(c => k.raw_counters[c] != null ? k.raw_counters[c] : "")
      ];
      lines.push(row.join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `per_opt_${PR.number ? "pr" + PR.number : "metrics"}.csv`;
    a.click();
  });

  renderAll();
})();
</script>
</body>
</html>
"""
