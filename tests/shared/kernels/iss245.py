# iss245.py - a kernel's types and constexpr values come from the file (#245).
import torch
import triton
import triton.language as tl

DEVICE = torch.device("cpu")


def configs():
    return [triton.Config({'WIDE': 16}, num_warps=4), triton.Config({'WIDE': 4})]


@triton.jit
def half(out, n, p, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out + offs, offs * (1.0 - p) + BLOCK, mask=offs < n)


@triton.jit
def pick(out, keep, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    k = tl.load(keep + offs, mask=offs < n)
    tl.store(out + offs, tl.where(k, 1.0, 2.0), mask=offs < n)


@triton.jit
def both(out, src, n, BLOCK: tl.constexpr = 8):
    offs = tl.arange(0, BLOCK)
    a, b = src + offs, out + offs
    tl.store(b, tl.load(a), mask=offs < n)


@triton.autotune(configs=configs(), key=['n'])
@triton.jit
def tuned(out, n, WIDE: tl.constexpr):
    offs = tl.arange(0, WIDE)
    tl.store(out + offs, offs * 1.0 + WIDE, mask=offs < n)


def run(x: torch.Tensor):
    out = torch.empty_like(x)
    n = out.numel()
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK']), )
    half[grid](out, n, 0.5, BLOCK=8)
    return out


with torch.no_grad():
    y = run(torch.rand(8, device=DEVICE))
print(f"{y[:4]}")
