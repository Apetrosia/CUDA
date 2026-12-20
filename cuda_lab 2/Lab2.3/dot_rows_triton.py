"""Variant 2 on Triton: scalar product of corresponding rows.

One Triton program handles BLOCK_M consecutive rows and walks the columns in
BLOCK_K chunks. For every chunk it loads a (BLOCK_M, BLOCK_K) tile of A and B,
multiplies elementwise and reduces along the column axis; the per-row scalar
accumulator stays in registers. @triton.autotune picks BLOCK_M / BLOCK_K /
num_warps / num_stages automatically.

Correctness is checked twice:
  * against the CPU double-precision reference (same check as the .cu files);
  * against the actual C++ dotRowsShared kernel, called through check_shared.exe
    on the very same binary inputs.

Usage:
    python dot_rows_triton.py [rows cols iters seed]
"""

import os
import subprocess
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

# ----------------------------------------------------------------------------
# Triton kernel
# ----------------------------------------------------------------------------


@triton.autotune(
    configs=[
        # BLOCK_M rows x BLOCK_K columns, varying warps / pipeline stages
        triton.Config({"BLOCK_M": 1, "BLOCK_K": 1024}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 1, "BLOCK_K": 2048}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 1, "BLOCK_K": 4096}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 1, "BLOCK_K": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 2, "BLOCK_K": 2048}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 2, "BLOCK_K": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 4, "BLOCK_K": 1024}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 4, "BLOCK_K": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 4, "BLOCK_K": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 8, "BLOCK_K": 512}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 8, "BLOCK_K": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 8, "BLOCK_K": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_K": 512}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 16, "BLOCK_K": 1024}, num_warps=8, num_stages=2),
    ],
    key=["rows", "cols"],
)
@triton.jit
def dot_rows_kernel(
    A,                      # *const float, rows x cols, row-major
    B,                      # *const float, rows x cols, row-major
    C,                      # *float, rows
    rows,                   # int
    cols,                   # int
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    row_ids = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_ids < rows
    row_base = row_ids * cols

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k in range(0, cols, BLOCK_K):
        col_ids = k + tl.arange(0, BLOCK_K)
        mask = row_mask[:, None] & (col_ids[None, :] < cols)
        offs = row_base[:, None] + col_ids[None, :]
        a = tl.load(A + offs, mask=mask, other=0.0)
        b = tl.load(B + offs, mask=mask, other=0.0)
        acc += tl.sum(a * b, axis=1)

    tl.store(C + row_ids, acc, mask=row_mask)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def run_cpp_shared(here, a, b, rows, cols, seed):
    """Run the real C++ shared-memory kernel on A/B, return C as numpy array."""
    exe = os.path.join(here, "check_shared.exe")
    if not os.path.exists(exe):
        raise FileNotFoundError(exe + " (compile check_shared.cpp first)")

    a_path = os.path.join(here, "_A.f32")
    b_path = os.path.join(here, "_B.f32")
    c_path = os.path.join(here, "_C.f32")
    a.detach().cpu().numpy().astype(np.float32).tofile(a_path)
    b.detach().cpu().numpy().astype(np.float32).tofile(b_path)
    subprocess.run([exe, a_path, b_path, c_path, str(rows), str(cols), str(seed)],
                   check=True)
    return torch.from_numpy(np.fromfile(c_path, dtype=np.float32).copy())


def cpu_reference(a, b, rows, cols):
    """Float64 reference with the same summation order as the .cu files."""
    a64 = a.double()
    b64 = b.double()
    return (a64 * b64).sum(dim=1).float()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    cols = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 12345

    dev = "cuda"
    torch.manual_seed(seed)
    a = (torch.rand(rows, cols, device=dev) * 2.0 - 1.0).contiguous()
    b = (torch.rand(rows, cols, device=dev) * 2.0 - 1.0).contiguous()
    c = torch.empty(rows, device=dev, dtype=torch.float32)

    # ---- C++ reference (real dotRowsShared kernel, same inputs) ----
    t0 = time.time()
    c_cpp = run_cpp_shared(here, a, b, rows, cols, seed).to(dev)
    cpp_wall = time.time() - t0

    # ---- Triton ----
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK_M"]),)

    def launch():
        dot_rows_kernel[grid](a, b, c, rows, cols)

    launch()  # first call also triggers autotuning
    torch.cuda.synchronize()
    best = dot_rows_kernel.best_config

    # ---- correctness ----
    c_ref = cpu_reference(a, b, rows, cols)
    max_cpp = (c_cpp - c_ref).abs().max().item()
    max_tri = (c - c_ref).abs().max().item()
    max_diff = (c - c_cpp).abs().max().item()
    tol = 1e-3 * (cols / 64.0)
    ok = max_tri <= tol and max_diff <= tol

    # ---- timing (CUDA events, median + mean, autotune already settled) ----
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    for _ in range(50):  # warmup, same idea as WARMUP in the .cu files
        launch()
    torch.cuda.synchronize()
    ev[0].record()
    for i in range(iters):
        launch()
        ev[i + 1].record()
    torch.cuda.synchronize()
    times = np.array([ev[i].elapsed_time(ev[i + 1]) for i in range(iters)])
    med = float(np.median(times))
    mean = float(times.mean())
    tmin = float(times.min())

    gflop = 2.0 * rows * cols / 1e9
    gbytes = (2 * rows * cols * 4 + rows * 4) / 1e9

    print(f"dot_rows_triton: rows={rows} cols={cols} iters={iters} seed={seed}")
    print(f"autotune best config: {best}")
    print(f"iterations (ms): " + " ".join(f"{t:.4f}" for t in times[:10]) +
          (" ..." if iters > 10 else ""))
    print(f"kernel time: median {med:.4f} ms, mean {mean:.4f} ms, min {tmin:.4f} ms")
    print(f"throughput: {gflop / (med * 1e-3):.2f} GFLOP/s, "
          f"{gbytes / (med * 1e-3):.2f} GB/s")
    print(f"check vs CPU double ref: max abs err triton {max_tri:.6g}, "
          f"cpp {max_cpp:.6g} (tol {tol:.6g})")
    print(f"check vs C++ dotRowsShared: max abs err {max_diff:.6g} (tol {tol:.6g}) "
          f"-> {'PASSED' if ok else 'FAILED'}")
    print(f"cpp harness wall time (one launch incl. file IO): {cpp_wall * 1e3:.1f} ms")

    # keep a machine-readable line for the report
    print(f"RESULT rows={rows} cols={cols} triton_median_ms={med:.4f} "
          f"triton_gflops={gflop / (med * 1e-3):.2f} "
          f"triton_gbps={gbytes / (med * 1e-3):.2f} "
          f"config={best} status={'PASSED' if ok else 'FAILED'}")

    for name in ("_A.f32", "_B.f32", "_C.f32"):
        try:
            os.remove(os.path.join(here, name))
        except FileNotFoundError:
            pass

    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
