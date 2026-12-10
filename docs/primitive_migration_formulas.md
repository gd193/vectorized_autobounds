# Primitive migration: formulas and implementation boundaries

Historical formula proposal for the completed provider migration (2026-10-16 baseline).
See the [provider catalog](../src/jnp_bounds/primitives/catalog.py) for implemented coverage. This document covers
`exp`, `log`, `pow` (including `sqrt`, `rsqrt`, and `cbrt`), `swish`/SiLU,
`gelu`, `abs`, `relu`, `leaky_relu`, and `hard_silu`. Softplus, sigmoid, and
tanh already have providers and are outside this migration's formula scope.
At the time of the proposal, the worktree contained an `exp` provider scaffold, registered for
degrees 1–3, whose numerical helpers still raised `NotImplementedError`.
Registration alone does not mean that migration is complete.

The intended first targets are degrees 1–3, float32 and float64. Unsupported
parameter/domain/degree combinations must be explicit. No legacy numerical
fallback is proposed. This is a formula specification, not an implementation
or a claim of floating-point certification.

## 1. Sources and evidence labels

The local PDFs are the primary references; section and printed page numbers
below refer to these versions:

- **[S]** Streeter and Dillon, [Sharp Taylor Polynomial Enclosures in One
  Dimension](../algo_papers/sharp_taylor_polynomial_enclosures.pdf),
  [arXiv:2308.00679v1](https://arxiv.org/abs/2308.00679v1).
  §3, Proposition 1: sharpness as a remainder-quotient hull; §4: derivative
  bounds; §5.1, Theorem 1 and Table 1: monotone derivatives; §5.2, Theorem 2:
  even Hessians; §7, Corollaries 1–2: guarded sharpness and fallback.
- **[A]** Streeter and Dillon, [Automatically Bounding the Taylor Remainder
  Series](../algo_papers/autobounds.pdf),
  [arXiv:2212.11429v3](https://arxiv.org/abs/2212.11429v3).
  §2.2–2.3: representation and composition; Chapter 3: tensor extensions.
  This version delegates the scalar sharpness results to [S]; do not confuse
  its theorem numbering with the earlier combined manuscript.
- **[M]** Streeter, [Universal Majorization-Minimization
  Algorithms](../algo_papers/universal_maj_min_algos.pdf),
  [arXiv:2308.00190v1](https://arxiv.org/abs/2308.00190v1).
  §2.2–3.1 motivates the use of enclosures in optimization. It does not supply
  additional stable scalar kernel formulas.

**Paper result** means the stated hypotheses are covered by a cited theorem.
**Derived here** means algebra or a finite-extrema argument supplied below.
**Open** marks a proof, numerical design, or API decision still needed.

Two source qualifications affect implementation:

1. [M] §2.2, Eq. (5), printed p. 3, has `(k+1)!` in a degree-`k`
   derivative bound. Use **`k!`**, as in [S] §4, Eq. (6). For example,
   `f(x)=x²`, center zero, degree 2 needs top coefficient 1, not 1/3.
2. [S] §5.2 requires twice differentiability, but the prose on p. 13 also
   suggests global use for ReLU, leaky ReLU, and hard-SiLU. Do not apply the
   smooth theorem to these directly. The standard hard-SiLU definition even
   gives a counterexample to that recipe; see §4.4. The piecewise derivations
   below avoid relying on this extension.

## 2. Shared contract and the smoothness split

Write `X=[a,b]`, center `c∈X`, and `z=x-c`. For degree `d≥1`, the mathematical
construction is

$$
T_{d-1}(x;c)=\sum_{i=0}^{d-1}\frac{f^{(i)}(c)}{i!}z^i,
\qquad F_d(x)=T_{d-1}(x;c)+I_d z^d.
$$

Define the **normalized remainder** (called `q_d` here to distinguish it from
an unnormalized remainder) by

$$
q_d(c,x)=\frac{f(x)-T_{d-1}(x;c)}{(x-c)^d},\quad x\ne c.
$$

The sharp mathematical coefficient is
`I_d = hull{q_d(c,x): x∈X, x≠c}`. A removable center value is
`q_d(c,c)=f^(d)(c)/d!`. This is [S] Proposition 1 for Taylor coefficients;
the same division argument works for any fixed polynomial with the correct
center value. For odd `d`, multiplying by `z^d` reverses interval endpoints
when `z<0`; the interval arithmetic layer must do that reversal.

**Smooth on the domain:** `exp`, `log`, powers on admissible smooth branches,
SiLU, and exact/approximate GELU. For degrees 1–3 we need the relevant
higher-order regularity, not merely existence of a first derivative.

**Continuous with kinks:** `abs`, ReLU, leaky ReLU (except the linear case),
and hard-SiLU. Their branch formulas must include the kink contributions;
returning zero for an AD second derivative almost everywhere is not a valid
bound across a kink.

Continuity alone is insufficient even for degree 1: a finite `I_1` requires
bounded secant slopes at the center. These piecewise polynomials are locally
Lipschitz, but `sqrt` and `cbrt` at zero are not. More generally, finite `I_d`
requires `f(x)-T_{d-1}(x;c)=O(|x-c|^d)` locally. Smoothness through order `d`
is sufficient; `C^(d-1)` alone is not.

At a genuine two-sided kink **at the center**, no finite degree-2 or degree-3
coefficient can repair a single fixed linear coefficient: the remainder is
order `|z|`, so division by `z^d` diverges on at least one side. An AD convention
at the kink does not change this fact. Start with degree 1 there; explicitly
reject higher degrees. A future one-sided exception would require matching
that branch's coefficients and a separate capability contract.

### 2.1 Smooth selection rules

**Paper result, [S] Theorem 1:** if `f^(d)` is increasing throughout `X`,

$$I_d=[q_d(c,a),q_d(c,b)].$$

Reverse the order for a decreasing derivative. The theorem is stated for an
interior center; an endpoint center uses the corresponding continuous limit
when it exists. A singleton region needs only its exact center value; a
smooth derivative limit is a useful consistent convention for its unused top
coefficient.

**Paper result, [S] Theorem 2:** if `f''` is even and decreasing on `[0,A]`,
and `X⊆[-A,A]`, define `r=clip(-c,a,b)`. Then

$$I_2=[\min(q_2(c,a),q_2(c,b)),\ q_2(c,r)].$$

**Paper result, [S] §4 and Corollaries 1–2:** otherwise, a valid smooth fallback
is `I_d = range_X(f^(d))/d!`. Obtain the range using certified critical-point
coverage or interval evaluation. Endpoint-only sampling is not a range proof.
A sign enclosure for `f^(d+1)` can establish eligibility for Theorem 1.
For this migration use finite formulas and precomputed, certified constants;
no iterative root search inside each GPU thread.

## 3. Smooth primitives

### 3.1 Exponential

**Target:** `f(x)=exp(x)`, degrees 1–3 on finite regions where the chosen
precision can represent the required results. All derivatives increase, so
Theorem 1 gives sharp endpoint coefficients.

**Derived here:** with `z=x-c`,

$$
q_d(c,x)=e^c E_d(z),\qquad
E_d(z)=\sum_{j=0}^{\infty}\frac{z^j}{(j+d)!},\qquad E_d(0)=1/d!.
$$

Away from cancellation:

$$
E_1(z)=\frac{\operatorname{expm1}(z)}z,\quad
E_2(z)=\frac{\operatorname{expm1}(z)-z}{z^2},\quad
E_3(z)=\frac{\operatorname{expm1}(z)-z-z^2/2}{z^3}.
$$

Use `I_d=[q_d(c,a),q_d(c,b)]`; the exact lower coefficients are `e^c/i!`.
These agree with [S] §5.1 specialized to base `e`.

**Implementation proposal:** bounded-length Horner series near zero;
`expm1`/scaled endpoint formulas away from zero. The expressions above are
identities, not stable code everywhere: `expm1(z)-z` still cancels, and
`exp(c)*exp(z)` can overflow in an intermediate even when `exp(x)` is finite.

**Open:** per-dtype series thresholds, truncation/error bounds, scaled large
separation formulas, and underflow behavior. Keep representable mathematical
cases separate from native overflow tests. `exp(100)` in float32 is an overflow
case, not a useful finite-enclosure accuracy test.

### 3.2 Logarithm

**Target:** `f(x)=log(x)`, degrees 1–3, `a>0`.
For `i≥1`, `f^(i)(c)/i! = (-1)^(i-1)/(i c^i)`.

**Derived here:** with `t=(x-c)/c > -1`,

$$
q_d(c,x)=c^{-d}L_d(t),\qquad
L_d(t)=\frac{\log(1+t)-\sum_{i=1}^{d-1}(-1)^{i+1}t^i/i}{t^d},
\qquad L_d(0)=\frac{(-1)^{d+1}}d.
$$

In particular, use `log1p(t)/t`, `(log1p(t)-t)/t²`, and
`(log1p(t)-t+t²/2)/t³` away from cancellation. Near zero use the series
`L_d(t)=Σ_{j≥0} (-1)^(d+j+1)t^j/(d+j)` with a bounded remainder.

**Paper result, [S] Table 1:**

- Odd `d`: `I_d=[q_d(c,b),q_d(c,a)]`.
- Even `d`: `I_d=[q_d(c,a),q_d(c,b)]`.

Reject regions meeting the nonpositive real domain. Do not turn a singular
or undefined input into a finite enclosure.

**Open:** stable wide-ratio evaluation when `(x-c)/c` rounds to `-1`, scale
handling near zero, and outward rounding budgets. The exact identity with
`log1p` does not by itself solve those floating-point cases.

### 3.3 Powers and root aliases

**Identity:** `f(x)=x^p` with a **static exponent** `p`. For a positive domain
`a>0`, every real fixed exponent has

$$
\frac{f^{(i)}(c)}{i!}=\binom pi c^{p-i},\qquad
f^{(d+1)}(x)=\left[\prod_{j=0}^{d}(p-j)\right]x^{p-d-1}.
$$

Thus the derivative is monotone: use Theorem 1 with the sign of the bracketed
constant. A zero constant corresponds to a polynomial case.

**Derived here:** for positive `c` and `t=(x-c)/c`,

$$
q_d(c,x)=c^{p-d}B_{p,d}(t),\quad
B_{p,d}(t)=\frac{(1+t)^p-\sum_{i=0}^{d-1}\binom pi t^i}{t^d},
\quad B_{p,d}(0)=\binom pd.
$$

Use `expm1(p*log1p(t))` before subtracting the nonconstant polynomial terms,
and a local binomial-tail series for small `|t|`. That series requires a
controlled convergence region (`|t|<1`), not an unrestricted tail expansion.

Handle these domains separately:

- **Nonnegative integer `p=n`:** use the finite binomial polynomial, including
  negative inputs and zero. If `n<d`, return exact fixed coefficients and
  `I_d={0}`; if `n=d`, `I_d={1}`. If `n>d`, the exact quotient is
  `Σ_{i=d}^n binom(n,i)c^(n-i)(x-c)^(i-d)`. Endpoint sharpness requires the
  derivative monotonicity test; otherwise use a valid polynomial/derivative
  range. Do not claim arbitrary zero-crossing powers are endpoint-sharp.
- **Negative integer powers:** exclude zero and use one sign-consistent
  domain. Monotonicity follows by examining `f^(d+1)` on that domain.
  The reciprocal has the particularly simple identity
  `q_d(c,x)=(-1)^d/(c^d x)`.
- **General noninteger powers:** initially require `a>0`. Their behavior on
  negative arguments is not the real odd-root convention.
- **`sqrt`:** `p=1/2`, with optional endpoint `a=0` when `c>0`. The finite
  quotient limits extend the positive-domain result continuously to zero.
  With `u=sqrt(x)` and `v=sqrt(c)>0`, cancellation-free identities are

  $$q_1=\frac1{u+v},\qquad q_2=-\frac1{2v(u+v)^2},\qquad
  q_3=\frac{u+3v}{8v^3(u+v)^3}.$$

- **`rsqrt`:** `p=-1/2`, strictly positive domain.
- **`cbrt`:** use the real cube root, including negative values on a
  strictly sign-consistent domain: initially require `a>0` or `b<0` for
  every supported degree, excluding zero endpoints as well as crossings.
  On a negative domain, odd reflection gives
  `q_d(c,x)=(-1)^(d+1) q_d(-c,-x)` using the positive branch.
  The real first divided difference is
  `q_1=1/(u²+uv+v²)`, with `u=cbrt(x)`, `v=cbrt(c)`.

At `c=0`, neither `sqrt` nor `cbrt` admits a finite centered degree-1
coefficient over a nontrivial region approaching zero. Reject that case.

**Open:** `cbrt` regions touching or crossing zero away from the center,
including degree 1. Even degree-1 crossings require an interior candidate:
for `c=1`, `X=[-1,1]`, the quotient reaches `4/3` at `x=-c/8=-1/8`,
which endpoints and the center limit miss. Also open: other noninteger
powers at boundary zero, bounded-cost treatment of large integer
exponents, and the exact static representation of rational exponents.
The current `cbrt -> pow(1/3)` binding must not silently choose ordinary
floating-point power semantics on negative arguments. Table 1 of [S] lists
some integer-power cases, not all the real-power extensions above.

### 3.4 SiLU / swish

**Identity:** `f(x)=x σ(x)` with the standard unit scale. A configurable
scale would be a distinct static parameter. Put
`s=σ(x)`, `q=s(1-s)`, `t=1-2s`. Useful exact derivatives are

$$
\begin{aligned}
f'&=s+xq,\\
f''&=q(2+xt),\\
f'''&=q\{3t+x(t^2-2q)\},\\
f^{(4)}&=q\{4(t^2-2q)+x(t^3-8tq)\}.
\end{aligned}
$$

**Paper-guided choice:** prioritize degree 2. The Hessian is even and decreases
from zero to its first positive turning point
`A≈3.435840993535`. For `X⊆[-A,A]`, apply Theorem 2. The displayed decimal is
orientation only; the guard needs a certified boundary/proof of monotonicity.
When the reflected center is inside `X`, its quotient simplifies to

$$q_2(c,-c)=\frac{\tanh(c/2)}{4c}+\frac{\sigma(c)(1-\sigma(c))}{2},
\qquad q_2(0,0)=1/4.$$

Outside that central region, first check whether `f'''` has one sign on `X`;
if so, Theorem 1 still gives a sharp degree-2 endpoint hull. Otherwise use
`range_X(f'')/2`, as suggested by [S] §5.2 and §7.

For degrees 1 and 3, use the same monotonicity/fallback template with `f''`
and `f^(4)` respectively. Do not extend the reflected-center rule to cubics.
A conservative alternative is to compose the new sigmoid provider with
multiplication by `x`; validity must be established for the chosen composition,
and the result should not be labeled a sharp scalar coefficient.

**Open:** stable endpoint remainder ratios for all three degrees, certified
critical-point constants, and derivative interval evaluations narrow enough
to be useful in the tails. Values such as `s*(1-s)` lose tail accuracy when
`s` rounds to 1; this derivative notation is not the prescribed evaluation.

### 3.5 GELU: distinguish exact and approximate functions

**Exact identity:** `f(x)=x Φ(x)`, where `Φ` and `φ` are the standard normal
CDF and density. The needed derivatives are

$$
\begin{aligned}
f'&=\Phi(x)+x\phi(x),\\
f''&=(2-x^2)\phi(x),\\
f'''&=x(x^2-4)\phi(x),\\
f^{(4)}&=(-x^4+7x^2-4)\phi(x).
\end{aligned}
$$

**Paper result applied to this identity:** the Hessian is even and decreasing
on `[0,2]`, so Theorem 2 applies on `X⊆[-2,2]`. At an included reflected center,

$$q_2(c,-c)=\frac{2\Phi(c)-1}{4c}+\frac{\phi(c)}2,
\qquad q_2(0,0)=\phi(0)=1/\sqrt{2\pi}.$$

Use `erf(c/sqrt(2))` or a controlled local series for `2Φ(c)-1` near zero.
Outside the central region use a monotone segment if eligible; otherwise
bound the Hessian using the endpoints and any included points from `{-2,0,2}`.
The global conservative bound is

$$I_2=[-\phi(2),\ \phi(0)]\quad\text{(a valid global fallback).}$$

A narrower local interval is preferable. For derivative-range fallbacks,
critical points for `f'` are `±sqrt(2)`, and those for `f'''` are
`±sqrt((7±sqrt(33))/2)`. This supplies finite candidates for degrees 1–3.

**Different identity:** JAX's `jax.nn.gelu` defaults to `approximate=True`,
which uses

$$g(x)=\tfrac12x\left[1+\tanh\!\left(\sqrt{2/\pi}(x+0.044715x^3)\right)\right].$$

The [JAX API](https://docs.jax.dev/en/latest/_autosummary/jax.nn.gelu.html)
explicitly distinguishes this from `approximate=False`. Bind the approximation
choice explicitly; the exact Gaussian formulas for `f` cannot be reused for
`g` without a separate proof.

**Proposal:** implement exact GELU degree 2 first. For approximate GELU, generic
composition through the new tanh provider is a candidate at degree 2, with
its own coefficient and containment checks. Degrees 1/3 need corresponding
tanh support or separate formulas; leave them unsupported until available.

**Open:** stable Gaussian-CDF divided differences, tail evaluation, rounding
bounds, and a proven central Hessian monotonicity region for approximate GELU.
Do not recycle approximate legacy critical-point values as certified guards.

## 4. Continuous, piecewise polynomial primitives

These formulas use branch algebra rather than an almost-everywhere Hessian.
A kink elsewhere in `X` does **not** by itself rule out degree 2 or 3:
if the center is inside a smooth branch, the quotient is bounded near the
center and all distant kink contributions can be included explicitly.

### 4.1 One finite-candidate rule

**Derived here:** suppose branch `j` is polynomial `P_j(x)`. On its portion of
`X`, form `N_j(x)=P_j(x)-T_{d-1}(x;c)`. Away from `c`,

$$
\frac{d}{dx}\frac{N_j(x)}{(x-c)^d}
=\frac{(x-c)N'_j(x)-dN_j(x)}{(x-c)^{d+1}}.
$$

The exact hull is obtained by evaluating the quotient at:

1. Every clipped branch endpoint, including internal kinks.
2. Every real root of `(x-c)N'_j(x)-dN_j(x)=0` inside that branch, excluding `c`.
3. The removable center limit, or the one-sided limits approached **through
   `X`** when `d=1` at a kink. Include both only when `X` extends to both
   sides. For example, hard-SiLU at `c=3`, `X=[3,4]` has `I_1={1}`; the
   left-hand slope `3/2` is outside this domain. Handle singleton regions
   separately as described in §2.1.

The quotient is continuous between these candidates, and any interior extremum
has zero derivative, so this finite set suffices. Constant-quotient branches
need only one endpoint/limit. For piecewise quadratics and `d≤3`, the stationary
polynomial has degree at most two. Linear/quadratic solves can be statically
unrolled; no per-query iterative solver is needed.

For numerical work, express each branch residual in `z=x-c` first, then
cancel exact factors where possible. Do not evaluate a literal subtractive
quotient near `c`. **Open:** stable quadratic solves with certified candidate
inclusion, nearly repeated roots, and outward evaluation budgets.

### 4.2 ReLU and absolute value

For ReLU `R(x)=max(0,x)`, the degree-1 quotient is

$$
q^R_1(c,x)=
\begin{cases}
0,&x,c<0,\\
1,&x,c>0,\\
x/(x-c),&c<0<x,\\
c/(c-x),&x<0<c.
\end{cases}
$$

Use the continuous branch limits at zero. Convexity makes this quotient
nondecreasing in `x`, hence `I_1` is its endpoint hull. At `c=0` with a
region crossing zero it is exactly `[0,1]`; one-sided regions need only their
own slope. This is a direct convex-secant argument, not a use of classical
second derivatives at the kink.

For `c≠0` and `d=2` or `3`, fixed coefficients come from the affine center
branch. The quotient is zero on that side and, on the opposite side,

$$q^R_d(c,x)=\frac{|x|}{(x-c)^d}.$$

Evaluate this at `a`, `b`, zero when included, and the stationary candidate
`x=-c/(d-1)` when it lies in the opposite branch and in `X`, together with
center limit zero. This gives a sharp coefficient in real arithmetic.
For degree 2 it reduces to
`I_2=[0,q^R_2(c,clip(-c,a,b))]`, defining the quotient as zero on the center side.
For degree 3 the opposite-side quotient has the sign of `x-c`; preserve it.

Use `abs(x)=2R(x)-x`:

- Degree 1: `I_1^abs=2 I_1^R-1`.
- Degrees 2/3, `c≠0`: `I_d^abs=2 I_d^R`.
- At center zero: degree 1 is `[-1,1]` for a two-sided region; degrees 2/3
  are not finite under the fixed-coefficient contract.

[S] Table 1 gives the absolute-value secant result. The higher-degree
piecewise formulas and candidate reduction above are derived here.

### 4.3 Leaky ReLU

Make the slope `α` an explicit finite static parameter, rather than embedding
the legacy default `0.01` into the enclosure identity. Algebraically,

$$L_\alpha(x)=\alpha x+(1-\alpha)R(x).$$

Therefore `I_1^L=α+(1-α)I_1^R`, and for `c≠0`,
`I_d^L=(1-α)I_d^R` for `d=2,3`. Use signed interval scaling when `α>1`;
the transformation is valid for any finite real `α`, not just `[0,1]`.

At center zero use the hull of the encountered slopes `{α,1}` for degree 1.
For `α=1` the function is linear and higher degrees are exact everywhere.
Otherwise a two-sided center kink has the same higher-degree obstruction as
ReLU. Native fixed coefficients must follow the actual selected JAX function;
its kink AD convention must not be mistaken for a mathematical derivative.

### 4.4 Hard-SiLU

Use the [standard JAX definition](https://docs.jax.dev/en/latest/_autosummary/jax.nn.hard_silu.html):

$$
H(x)=x\,\operatorname{clip}((x+3)/6,0,1)=
\begin{cases}
0,&x\le-3,\\
x^2/6+x/2,&-3<x<3,\\
x,&x\ge3.
\end{cases}
$$

This is `C0`, not `C1`, at `±3`. The slope jumps are `0→-1/2` at `-3` and
`3/2→1` at `3`. The ordinary second derivative `1/3` in the middle and zero
outside omits these jumps and cannot bound crossing-region remainders.

**Use §4.1 with exactly three branches.** Degree 1 works at any center;
degrees 2/3 initially require `c≠±3`. At a center in the middle branch,
the local limits are `q_1(c,c)=c/3+1/2`, `q_2(c,c)=1/6`, `q_3(c,c)=0`.
On the outer branches, higher-degree local limits are zero. If the entire
region lies in one branch, use that exact polynomial and its lower-degree
quotient range; no kink treatment is needed.

**Counterexample to applying [S] Theorem 2 globally:** take `c=4`, `X=[2,5]`.
Then `T_1(x;c)=x`, `q_2(4,2)=-1/12`, and `q_2(4,5)=0`.
The reflected-center recipe chooses `clip(-4,2,5)=2` and would set the upper
coefficient to `-1/12`. At `x=5` this gives an upper value `5-1/12< H(5)=5`.
Thus it fails for this standard definition. It is uncertain whether the paper
intended another hard activation; its prose is not sufficient support for the
current implementation's Hessian shortcut.

For degree-0 range utilities, the finite critical candidates are endpoints
and `-3`, `-3/2`, `3` when included. Such a range is not a substitute for the
centered degree-1/2/3 quotient above.

## 5. Numerical and API boundaries

### Fixed coefficients versus mathematical formulas

The paper results use exact Taylor coefficients of a real function. Our
providers store native JAX forward/JVP coefficients below degree `d` and an
interval only at degree `d`. Those are different arithmetic contracts.

If the stored polynomial differs by `Σ δ_i z^i`, then its mathematical
quotient differs by `-Σ δ_i z^(i-d)`. A nonzero lower-order discrepancy can
therefore be unbounded as `z→0`; padding only the top coefficient cannot
universally repair it. Similarly, exact containment of a continuous real
function at the center requires its exact value, whereas the repository fixes
the rounded native value there.

Keep **mathematical quotient checks**, **native coefficient equality**, and
**evaluation against the native forward function** separate. Floating-point
rounding, including native evaluation's discontinuities and fusion choices,
needs its own analysis. This document does not claim that the paper proofs
alone certify the stored polynomial. Record failures under the existing
containment policy; do not silently widen fixed coefficients or change models.

### Provider organization and fused kernels

- Keep mathematics/numerics in the primitive package, shared coefficient and
  interval plumbing in the existing common layers, and graph binding separate.
  Select primitive, degree, dtype, exponent/slope, and GELU variant in Python.
- Preserve endpoint versus midpoint/radius representation through the existing
  codecs. Mathematical endpoint selection does not authorize replacing the
  requested storage representation or ignoring codec rounding.
- Domain/branch predicates depend on each input region and may remain in the
  kernel. Static selection removes dispatch overhead; it does **not** imply
  zero branch cost, identical register pressure, or measured performance.
- Use fixed-size candidate lists and static loops for the piecewise formulas.
  Avoid intermediate GPU launches/arrays merely to select a formula. Verify
  generated device code and registers before asserting fused-kernel parity.
- Reject invalid requests explicitly. For data-dependent invalid lanes under
  JIT/Warp, the reporting mechanism remains **open**: choose a documented
  checked boundary or validity mechanism rather than a Python exception that
  cannot execute inside a traced device kernel. Do not return plausible bounds
  for invalid lanes.

## 6. Migration order and acceptance

1. **Complete `exp`, then add `log` and positive-domain powers.** Their endpoint
   sharpness is established; the main work is stable evaluation and explicit
   domains. Specialize `sqrt`, reciprocal, and `rsqrt` where it reduces work.
2. **Implement one piecewise affine core for ReLU, abs, and leaky ReLU.**
   Add degree 1 at all centers and degrees 2/3 away from kinks. Keep the kink
   rejection explicit in the public capability/domain contract.
3. **Implement hard-SiLU's three-branch candidate rule.** Remove the
   almost-everywhere Hessian shortcut when the replacement is validated.
4. **Implement exact GELU and SiLU, degree 2 first**, then degrees 1/3 using
   guarded endpoint bounds and derivative-range fallbacks. Keep approximate
   GELU separate. Wider fallbacks are acceptable when labeled accurately.
5. **Add Warp factories only for validated formulas.** Finish one primitive's
   public dispatch and removal of its replaced legacy code at a time.

Reuse the existing TOML cases and shared parametrized tests; do not create a
second test framework or archive old checks. For each migrated provider cover:

- Degrees, precision, and both interval representations; scalar and batched
  evaluation; eager/JIT and supported Warp execution.
- Exact center and endpoint-center cases, zero width, narrow intervals, tails,
  representable subnormal cases, and overflow as a separate expected behavior.
- Kinks inside the region, kinks at centers/endpoints, both signs of odd-degree
  monomials, and each allowed exponent/slope/GELU variant.
- Sharp quotient endpoints where proved; derivative-range containment where
  only fallback validity is claimed. Use high-precision references and guarded
  extrema, not a dense grid presented as proof.
- Native forward/JVP fixed coefficients and composed public API behavior.
  Integration must preserve the actual function identity and static parameters.

**Outstanding before claiming completion:** stable divided differences and
rounding budgets; rigorous guard constants for SiLU; approximate-GELU scope;
zero-crossing fractional powers; device-side invalid-domain reporting; and
floating-point validity with native fixed coefficients. None is resolved merely
by wiring up a registry entry.

### Checks performed for this document

Symbolic checks confirmed the three rationalized square-root quotients, SiLU
derivatives through order four, and GELU's fourth derivative. Exact rational
arithmetic confirmed the hard-SiLU counterexample. High-precision sampling of
63 hard-SiLU center/region/degree combinations agreed with the finite-candidate
hulls. These checks support the derivations; sampling is not a proof or a
validation of future float32/float64 kernels. No implementation or test-suite
changes were made for this document.
