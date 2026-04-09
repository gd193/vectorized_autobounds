# Elementwise Enclosure Repair Task

## Goal

Fix all 10 elementary function enclosures in `elementwise_enclosures.py` so
that every combination of **(function × dtype × degree)** passes the test suite
in `test_enclosures.py`.

The numpy implementation is the **source of truth** before porting to GPU.
Because every line of numpy logic will be translated 1-to-1 into a Warp GPU
kernel that runs on a **single scalar thread**, the implementation style must
respect strict GPU constraints from the start (see §4).

---

## 1. Mathematical Background

### 1.1 Degree-k Taylor Enclosure

Given a function `f`, a center point `x0`, and a trust region `[arg_l, arg_u]`,
a **degree-k Taylor enclosure** has the form:

```
f(x) ∈ [ P(x) + pk_l · (x−x0)^k ,  P(x) + pk_u · (x−x0)^k ]   ∀ x ∈ [arg_l, arg_u]
```

where `P(x) = f(x0) + f'(x0)(x−x0) + ... + f^(k-1)(x0)/(k−1)! · (x−x0)^(k-1)`
is the degree-(k−1) Taylor polynomial (the deterministic prefix), and
`[pk_l, pk_u]` is the **interval coefficient** that bounds the k-th remainder.

The interval coefficient is the range of the **k-th Taylor remainder ratio**:

```
r_k(x) = [ f(x) − P(x) ] / (x − x0)^k
```

with L'Hôpital limit at x = x0:

```
lim_{x→x0} r_k(x) = f^(k)(x0) / k!
```

So the task for each degree-k enclosure is to find tight `[pk_l, pk_u]` such
that `pk_l ≤ r_k(x) ≤ pk_u` for all `x ∈ [arg_l, arg_u]`.

### 1.2 Coefficient layout by degree

| Degree | Return shape | Layout |
|--------|-------------|--------|
| 1 | `(n, 3)` | `[p0, pk_l, pk_u]` |
| 2 | `(n, 4)` | `[p0, p1, pk_l, pk_u]` |
| 3 | `(n, 5)` | `[p0, p1, p2, pk_l, pk_u]` |

where `p0 = f(x0)`, `p1 = f'(x0)`, `p2 = f''(x0)/2`.

### 1.3 Theorem 2 — Sharp Degree-2 Enclosure (Even-Symmetric Hessian)

For functions whose **second derivative is even-symmetric and has a global
maximum at 0** (i.e. `f''(x) = f''(−x)` and `f''` is monotonically decreasing
for `x ≥ 0`), the ratio `r2(x)` has a provable structure:

- `r2(x)` is **strictly increasing** on `[arg_l, −x0]` and strictly decreasing
  on `[−x0, arg_u]` (with appropriate clamping).
- Therefore the **maximum of `r2` over `[arg_l, arg_u]`** is always at the
  single point `c = clamp(−x0, arg_l, arg_u)`.
- The **minimum of `r2`** is always at one of the two endpoints `arg_l` or
  `arg_u`.

This yields a **3-evaluation O(1) algorithm** for the tightest possible degree-2
upper bound — no hessian safety nets or overshoot sampling needed:

```python
c    = clip(-x0, arg_l, arg_u)
pk_u = r2(c)                           # exact maximum
pk_l = min(r2(arg_l), r2(arg_u))       # exact minimum
```

**Functions that satisfy Theorem 2 conditions (degree 2 only):**

| Function | Why it qualifies |
|----------|-----------------|
| `softplus` | f''(x) = σ'(x) = σ(x)(1−σ(x)), even-symmetric, max at 0 |
| `swish`    | f''(x) = 2σ'(x) + xσ''(x), even-symmetric, max at 0 |
| `gelu`     | f''(x) = φ(x)(2−x²), even-symmetric, max at 0 |
| `hard_silu`| f''(x) = 1/3 on (−3,3), 0 outside — even-symmetric, max at 0 |

**Functions that do NOT qualify:**

| Function | Why not |
|----------|---------|
| `sigmoid` | f''(x) is **odd-symmetric**: f''(−x) = −f''(x) |
| `exp` | f''(x) = eˣ, not even-symmetric |
| `log` | f''(x) = −1/x², domain not symmetric around 0 |
| `abs`, `relu`, `leaky_relu` | piecewise linear, f'' = 0 (delta at kink) |

For sigmoid at degree 2, use the multi-point sampling approach with Hessian
safety net at the critical points `±arcosh(2) ≈ ±1.317`.

---

## 2. Files

```
numpy_elem_enclosures/
  elementwise_enclosures.py   ← EDIT THIS to fix enclosures
  test_enclosures.py          ← DO NOT EDIT (test oracle)
  TASK.md                     ← this file
```

### Running the tests

```bash
cd /path/to/numpy_elem_enclosures
python test_enclosures.py
```

A passing combination prints:
```
[PASS] sigmoid      deg2 float32  viol=3.1e-07  width=1.234e-02  tightness=1.001
```

A failing combination prints `[FAIL]` followed by one or more `!!` lines
describing the specific failure mode.

---

## 3. Pass Criteria (enforced by `test_enclosures.py`)

For each (function, dtype, degree) combination:

| Check | Condition |
|-------|-----------|
| **Validity** | max violation ≤ `1e-5` (fp32) / `1e-12` (fp64) |
| **Sanity** | `pk_l ≤ pk_u` everywhere |
| **Tightness (Theorem 2)** | reported width / empirical width ≤ `1.005` (fp32) / `1.0001` (fp64) |
| **Tightness (general)** | reported width / empirical width ≤ `1.20` |
| **Theorem 2 sharpness** | `|pk_u − r2(clamp(−x0))| ≤ 1e-4` (fp32) / `1e-9` (fp64) |
| **NaN/Inf** | no non-finite values in any output coefficient |
| **Cross-degree** | deg-3 mean width < 95% of deg-2 mean width on smooth functions |

Ground truth is always evaluated in **float64** even when testing fp32 enclosures
(so fp32 rounding errors in the enclosure itself are visible, not hidden by
rounding in the reference).

---

## 4. GPU Kernel Constraints

The numpy implementation must be **directly portable** to a Warp GPU kernel
where each thread processes **one scalar triple** `(x0, arg_l, arg_u)`.

### Allowed operations (numpy → Warp equivalent)

| NumPy | Warp | Notes |
|-------|------|-------|
| `np.exp(x)` | `wp.exp(x)` | scalar only |
| `np.log(x)` | `wp.log(x)` | scalar only |
| `np.abs(x)` | `wp.abs(x)` | scalar only |
| `np.sqrt(x)` | `wp.sqrt(x)` | scalar only |
| `scipy.special.erf(x)` | `wp.erf(x)` | scalar only |
| `np.minimum(a, b)` | `wp.min(a, b)` | scalar only |
| `np.maximum(a, b)` | `wp.max(a, b)` | scalar only |
| `np.clip(x, lo, hi)` | `wp.clamp(x, lo, hi)` | scalar only |
| `np.where(c, a, b)` | `wp.where(c, a, b)` | scalar only |
| `if degree == k:` | `if wp.static(degree == k):` | compile-time branch |
| `a > b` (scalar bool) | `a > b` | runtime scalar comparison |

### NOT allowed

| Construct | Reason |
|-----------|--------|
| `np.minimum.reduce(arr)` / `np.min(arr)` over array | no arrays on GPU thread |
| `for x in samples:` loops | no runtime loops (unrolled only via `wp.static`) |
| `np.linspace`, `np.arange` | no array allocation |
| `scipy` functions other than `erf` | not available in Warp |
| `np.vectorize`, list comprehensions | vectorized dispatch unavailable |
| Dynamic `if` on array booleans (`np.any`, `np.all`) | must be scalar boolean |
| `np.concatenate`, `np.stack` | no dynamic arrays |

### Register pressure

Each scalar variable (float, bool) consumes one register. GPU threads typically
share a register file of ~65536 registers across 32–64 concurrent threads.
**Exceeding ~64 live scalars per thread causes register spilling to slow local
memory.** Guidelines:

- Compute and consume values immediately; don't accumulate many live floats.
- Use `min(a, min(b, c))` chains rather than intermediate arrays.
- The degree-k branch (`if wp.static(degree == k)`) is zero-cost — the compiler
  eliminates dead branches entirely.

### Return types (fixed per degree)

```python
degree == 1  →  vec3  = (p0, pk_l, pk_u)
degree == 2  →  vec4  = (p0, p1, pk_l, pk_u)
degree == 3  →  CubicEnclosure struct = {p0, p1, p2, p3_l, p3_u}
```

The numpy equivalents use `np.column_stack([...])` which maps directly.

---

## 5. Function Checklist

Work through functions in this order (simplest first). For each:
1. Run `python test_enclosures.py 2>&1 | grep -A3 "FAIL.*<func_name>"`
2. Identify which checks fail
3. Fix `enclosure_<func_name>` in `elementwise_enclosures.py`
4. Re-run until `[PASS]` for all 6 combinations (2 dtypes × 3 degrees)

### Tier 1 — Monotone or piecewise linear (no Theorem 2)

- [ ] `exp`
  - Monotone and convex for all degrees. `r_k(x)` is monotone in `x` — so
    `pk_l = min(r_k(arg_l), r_k(arg_u), limit_at_x0)` and symmetrically for
    `pk_u`. No hessian net needed.
  - Common failure: incorrect center-limit value for degree 2/3.

- [ ] `log`
  - Monotone, strictly concave. Same endpoint + center-limit strategy as `exp`.
  - Common failure: `arg_l` not clamped to `> 0` before passing to `log`, causing
    NaN in the ratio.

- [ ] `relu`
  - Piecewise linear. `r_k = 0` for `k ≥ 2` (f'' = 0 a.e.). At degree 2/3,
    `pk_l = pk_u = 0` everywhere except for trust regions straddling x=0 where
    the kink creates a non-zero ratio.
  - Must sample the kink point `x = 0` explicitly: `r_k(clamp(0, arg_l, arg_u))`.
  - Common failure: missing kink sample, or incorrect `p1` when `x0 = 0`.

- [ ] `leaky_relu`
  - Same as relu but slope is `0.01` for `x < 0`. At degree 2/3, `pk_l = pk_u = 0`
    except near the kink.
  - Common failure: same kink-sampling issue as relu.

- [ ] `abs`
  - Same structure. Kink at `x = 0`. Slope is `±1`.
  - Common failure: degree 1 — missing kink sample causes incorrect `pk_u` when
    trust region straddles 0. Degree 2 — `pk_l = pk_u = 0` always (f'' = 0).

### Tier 2 — Smooth with hessian extrema (no Theorem 2)

- [ ] `sigmoid`
  - Does NOT qualify for Theorem 2 (odd-symmetric Hessian).
  - **Degree 1**: `r1(x) = (σ(x) − σ(x0)) / (x − x0)`. Critical points of σ'
    inside `[arg_l, arg_u]` must be sampled. σ' has a max at x=0.
    Hessian safety net: check `x = 0` if it falls in the trust region.
  - **Degree 2**: σ'' has extrema at `±arcosh(2) ≈ ±1.317`. Sample these if they
    fall in `[arg_l, arg_u]`. Also sample two overshoot candidate points.
  - **Degree 3**: σ''' has extrema near `0` and `±2.5` (heuristic). Sample these.
  - Common failure: missing hessian critical point sample → `pk_u` too small →
    validity violation.

### Tier 3 — Smooth, Theorem 2 at degree 2

For these four, **degree 2 must use the exact 3-evaluation Theorem 2 algorithm**.
Degrees 1 and 3 use the general multi-point approach.

- [ ] `softplus`
  - `f = log(1 + eˣ)`, `f' = sigmoid`, `f'' = sigmoid'`, `f''' = sigmoid''`.
  - Degree 1 general path: sample endpoints + `r_c` at `clamp(−x0)` + hessian
    net for σ range over `[arg_l, arg_u]`.
  - **Degree 2 (Theorem 2)**: `pk_u = r2(clamp(−x0))`, `pk_l = min(r2(arg_l), r2(arg_u))`.
  - Degree 3 general path: hessian net uses `σ''` extrema at `±arcosh(2)`.

- [ ] `swish`
  - `f = x·sigmoid(x)`, `f'' = 2σ' + xσ''`.
  - Degree 1 general path: hessian net uses range of `f'` over trust region.
    `f'` has a local minimum around `x ≈ −1.28`.
  - **Degree 2 (Theorem 2)**: same 3-evaluation pattern.
  - Degree 3 general path: `f'''` has a critical point near `x = 0`.

- [ ] `gelu`
  - `f = 0.5x(1 + erf(x/√2))`, `f'' = φ(x)(2−x²)` where `φ = N(0,1)` pdf.
  - **Degree 2 (Theorem 2)**: same 3-evaluation pattern.
  - Degree 3 general path: `f''' = xφ(x)(x²−4)`, critical point at `x = 0` and
    sign changes near `x = ±2`.
  - Common failure: missing `clamp(−x0)` sample in old non-Theorem-2
    implementations → `pk_u` too small.

- [ ] `hard_silu`
  - `f = x · clamp((x+3)/6, 0, 1)`, piecewise quadratic on `(−3, 3)`.
  - `f''(x) = 1/3` for `|x| < 3`, else `0`. Even-symmetric, max at 0.
  - **Degree 2 (Theorem 2)**: same 3-evaluation pattern.
  - Degree 3: `f''' = 0` everywhere (piecewise quadratic), so `pk_l = pk_u = 0`.
    But trust regions crossing `x = ±3` create non-trivial cubic-like behaviour;
    sample kinks at `±3` explicitly.
  - Common failure: degree 3 omitting kink samples at `±3`.

---

## 6. Common Failure Modes

### Validity violation (`viol > threshold`)
`pk_u` is too small — the true maximum of `r_k` over the trust region was not
sampled. Fix: add the missing critical point (hessian extremum, kink, or
symmetry anchor) to the sampling set.

### Inverted bounds (`pk_l > pk_u`)
Arithmetic overflow or cancellation in the ratio formula near `x = x0`. Fix:
ensure the L'Hôpital branch fires correctly when `|delta| < EPS_RATIO`.

### Tightness failure (`excess_ratio > tolerance`)
`pk_u` is much larger than the true maximum. Cause: extra heuristic sample
points (overshoot candidates, unnecessary hessian net points) that happen to
evaluate to higher-than-true ratio values due to floating-point cancellation.
Fix: remove spurious extra samples, or ensure Theorem 2 path is used where
applicable.

### Theorem 2 sharpness failure
`pk_u ≠ r2(clamp(−x0))`. Cause: the degree-2 path is still using the old
multi-point `max(...)` formula instead of the exact single-point assignment.
Fix: replace the degree-2 block with:
```python
if degree == 2:
    c    = clip(-x0, arg_l, arg_u)
    r_l  = ratio(arg_l, x0, p0, p1, p2)
    r_u  = ratio(arg_u, x0, p0, p1, p2)
    pk_l = min(r_l, r_u)
    pk_u = ratio(c,     x0, p0, p1, p2)
    return column_stack([p0, p1, pk_l, pk_u])
```

### NaN in coefficients
`log` of a non-positive number, or `0/0` not handled by L'Hôpital branch.
Fix: guard `safe_x0 = max(x0, EPS)` for log, and verify `EPS_RATIO = 1e-6` is
large enough to catch the singularity before division.

### Cross-degree failure (deg3 not tighter than deg2)
A degree-3 implementation is accidentally returning degree-2 results (e.g.,
`p2` always zero for a smooth function). Check that `p2 = f''(x0) / 2` is
computed and used correctly in the ratio formula for degree 3.


---

## 7. Iterative Workflow

```
for each function in Tier 1, 2, 3 order:
    while not all 6 combinations pass:
        1. run: python test_enclosures.py 2>&1 | grep -E "(PASS|FAIL).*<func>"
        2. identify the failing check from the !! lines
        3. edit enclosure_<func> in elementwise_enclosures.py
        4. re-run tests
    confirm: 6/6 PASS for this function before moving to the next
```

Fix one function at a time. Do **not** change `test_enclosures.py`.
Do **not** introduce numpy array operations that cannot be expressed as scalar
Warp operations (see §4 constraints table).

When all 60 combinations pass, the numpy implementation is ready for
direct translation into Warp kernels.

---

## 8. Standard Boilerplate Patterns

To prevent floating-point `0/0` `NaN` explosions when sampling ratios near `x = x0`, you **must** use the following `safe_ratio` closure patterns. Do not invent custom division guards. 

These patterns strictly adhere to the `np.where(condition, true_val, false_val)` format, which translates perfectly to `wp.where()` on the GPU.

### Degree 1 Safe Ratio Boilerplate
Use this when you need to sample `r1(x)` at boundaries or kinks.
```python
def safe_ratio_d1(x, x0, p0, limit_val):
    """
    Computes (f(x) - p0) / (x - x0).
    limit_val must be exactly f'(x0).
    """
    dx = x - x0
    fx = f(x)  # Replace with actual numpy evaluation of f(x)
    ratio = (fx - p0) / dx
    return np.where(np.abs(dx) < 1e-7, limit_val, ratio)
```

### Degree 2 Safe Ratio Boilerplate (Theorem 2)
Use this exact closure for your Theorem 2 boundary and symmetry point evaluations.
```python
def safe_ratio_d2(x, x0, p0, p1, limit_val):
    """
    Computes (f(x) - (p0 + p1*dx)) / dx^2.
    limit_val must be exactly f''(x0) / 2.0.
    """
    dx = x - x0
    fx = f(x)  # Replace with actual numpy evaluation of f(x)
    P = p0 + p1 * dx
    ratio = (fx - P) / (dx ** 2)
    return np.where(np.abs(dx) < 1e-7, limit_val, ratio)
```

### Degree 3 Safe Ratio Boilerplate
Use this when evaluating `r3(x)` at internal 4th-derivative roots or boundaries.
```python
def safe_ratio_d3(x, x0, p0, p1, p2, limit_val):
    """
    Computes (f(x) - (p0 + p1*dx + p2*dx^2)) / dx^3.
    limit_val must be exactly f'''(x0) / 6.0.
    """
    dx = x - x0
    fx = f(x)  # Replace with actual numpy evaluation of f(x)
    P = p0 + p1 * dx + p2 * (dx ** 2)
    ratio = (fx - P) / (dx ** 3)
    return np.where(np.abs(dx) < 1e-7, limit_val, ratio)
```

### Unrolled Max/Min Accumulator Boilerplate
When you need to find the maximum or minimum across multiple candidate points (e.g., endpoints + internal roots), **do not** put them in a list and call `np.max([...])`. You must unroll the checks using scalar-compatible `np.maximum` and `np.minimum` so it ports 1-to-1 to Warp registers:

```python
# GOOD: Warp-compatible scalar chaining
pk_u = np.maximum(safe_ratio_d3(arg_l, ...), safe_ratio_d3(arg_u, ...))

# Conditionally update with internal root if it falls inside the trust region
is_inside = (root_1 >= arg_l) & (root_1 <= arg_u)
pk_u = np.where(is_inside, np.maximum(pk_u, safe_ratio_d3(root_1, ...)), pk_u)
```

***

### Why this guarantees success for your agent:
1. **The `limit_val` Signature:** By forcing the agent to pass `limit_val` into the closure, it forces the agent to explicitly derive and calculate the exact mathematical limit (e.g., `f'''(x0)/6`) using your ground-truth derivatives, rather than guessing what the fallback should be.
2. **The `np.where` Rooting:** If an agent tries to write `if abs(dx) < 1e-7:` it will crash in NumPy because `dx` is an array. This boilerplate forces them into the correct vectorized logic that mirrors GPU branching. 
3. **The `is_inside` Guard:** The unrolled maximum boilerplate prevents the agent from attempting to index or dynamically slice arrays (e.g., `roots[roots > arg_l]`), which is strictly banned in Warp kernels. `np.where` securely masks the updates without altering memory sizes!

If you add these and set your agent loose on `elementwise_enclosures.py`, I would expect to see the board light up green very quickly. Let me know if you hit any roadblocks with the Tier 3 functions when the agent starts iterating!