# per_opt — Nsight-Compute-Style ROCm Kernel Performance Analyzer

`per_opt` automates PR checkout, CMake/Ninja compilation, multi-pass `rocprofv3` profiling on AMD Instinct GPUs (via Slurm on `alola` or local GPU), hierarchical roofline modeling, hardware bottleneck diagnosis, and generates a single self-contained interactive HTML report.

## Install (alola / Linux / WSL)

```bash
git clone https://github.com/ozturkosu/per_opt.git
cd per_opt
./install.sh
export PATH="$HOME/.local/bin:$PATH"   # if not already in ~/.bashrc
```

## Usage

```bash
# Analyze a GitHub PR end-to-end (outputs ./per_opt_pr16494.html)
per_opt https://github.com/ROCm/rocm-libraries/pull/16494

# Save to a custom path and also copy to Windows Desktop (from WSL)
per_opt https://github.com/ROCm/rocm-libraries/pull/16494 -o my_report.html --desktop

# Override GPU / Slurm partition / build target / runtime args
per_opt https://github.com/ROCm/rocm-libraries/pull/16494 --gpu gfx950-mi355x --partition miopen --account miopen --target tile_example_gemm_permute --run-args "--benchmark"

# Profile any custom GPU binary directly
per_opt --cmd "/path/to/binary --benchmark" -o custom.html

# Regenerate HTML instantly from a saved JSON bundle
per_opt --from-json per_opt_pr16494.json -o per_opt_pr16494.html
```
