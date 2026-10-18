# Sine and cosine: scalar enclosures and composition

Status: implementation plan, 2026-10-18. Start with degrees 1–2, JAX then
Warp, float32/float64, and both interval representations. Leave subnormal
work separate. Keep fixed coefficients below the requested degree; only the
top degree has interval coefficients. This plan changes no kernels or tests.

## 1. Decide which growth we are removing

Write the input offset as `z=x-x0`, with `|z|<=r`. Distinguish increasing the
radius `r` from translating an activation center `c` through many periods.
Neither should create larger *global coefficient bounds* solely because the
trigonometric argument is large.

For a quadratic inner enclosure `u=c+g*z+A*z²`, ordinary expansion and degree
reduction of an outer quadratic introduce

$$B_{\mathrm{generic}}=f'(c)A+Q(g+Az)^2.$$

Its `Q*A²*r²` contribution grows quadratically in the top coefficient and
can grow quartically after evaluating `B*z²`. **Remove this avoidable growth
with the transfer in §3.** The bound below holds with `g,A` fixed; it does not
remove inherited coefficient width or dependence lost through matrix products.

However, a single fixed quadratic enclosure cannot have globally bounded
evaluated width for sin/cos. In exact reals, consider

$$\sin z\in z+I z^2,\qquad z\in[-r,r],\quad r\ge\pi.$$

Evaluation at `z=±pi` forces `[-1/pi,1/pi]` into `I`, hence
`width(r+I*r²) >= 2*r²/pi`. For cosine centered at zero, the center limit and
`z=2*pi` similarly force `[-1/2,0]` into its top coefficient once `r>=2*pi`.
Sharper scalar formulas or wrapping the phase do not remove this obstruction.

Recommendation: implement the coefficient-growth fix first within the current
representation. If the requirement is also to keep *evaluated* sine/cosine
bounds inside `[-1,1]`, include the separate range intersection described in
§5. Do not promise that a scalar-provider change achieves both.

## 2. Scalar formulas

**Sources.** [Sharp Taylor Polynomial Enclosures in One Dimension][S], §5.1
Theorem 1, §5.2 Theorem 2, and §7.1 Corollary 1 provide the ingredients.
§5.1 explicitly discusses sin/cos on derivative-monotone intervals; §7.1
gives a derivative-range fallback. Its conclusion leaves globally sharp
periodic enclosures open. The local [AutoBound manuscript][A], v3, separates
these scalar results into the companion paper; its §2.2–2.3 supplies the
representation and composition setting.

For `f=sin` or `cos`, `c∈X=[a,b]`, use

$$q_d(c,x)=\frac{f(x)-T_{d-1}(x;c)}{(x-c)^d},\qquad
q_d(c,c)=f^{(d)}(c)/d!.$$

Select the scalar interval with constant work:

1. If `f^(d)` is monotone on `X`, use the hull of endpoint quotients
   (Theorem 1). Certify the guard with the periodic derivative-range helper.
2. For degree 2, also exploit Theorem 2 by translation and, if needed,
   negation. Let `p` be an extremum of `f''`: `p=pi/2+k*pi` for sine,
   `p=k*pi` for cosine. If `X⊆[p-pi,p+pi]`, set
   `x*=clip(2*p-c,a,b)`. Then the hull of
   `{q2(c,a), q2(c,b), q2(c,x*)}` is sharp in exact reals.
   Indeed, after translating by `p`, either `f` or `-f` has Hessian
   `cos(t)`, even and decreasing for `t∈[0,pi]`. This is an application of
   the paper's theorem, not a claimed global periodic sharpness theorem.
   Choose a candidate `p` near the interval midpoint and verify the guard;
   do not enumerate every period. Endpoint centers use continuous limits.
3. Otherwise use `range_X(f^(d))/d!` (Corollary 1). This is valid but generally
   not sharp. In particular `I1⊆[-1,1]` and `I2⊆[-1/2,1/2]` in exact reals.

Use a periodic range helper for sin, cos, and their signed derivative cycle.
An interval spanning a full period has range `[-1,1]`; otherwise use endpoint
values and inclusion of a maximum/minimum. This requires a fixed number of
phase checks, not a loop proportional to the number of periods. Derivative
extrema are guard/range candidates, not generally quotient-extremum candidates.

### Stable quotient evaluation

Set `t=x-c`, `s=sin(c)`, `k=cos(c)`, and `sinc(t)=sin(t)/t`, with `sinc(0)=1`.
For degree 1, use the secant identities

$$q_{1,\sin}=\cos(c+t/2)\operatorname{sinc}(t/2),\qquad
q_{1,\cos}=-\sin(c+t/2)\operatorname{sinc}(t/2).$$

For degree 2, shared helpers give

$$C(t)=-\tfrac12\operatorname{sinc}(t/2)^2,
\qquad S(t)=\frac{\sin t-t}{t^2},$$
$$q_{2,\sin}=sC(t)+kS(t),\qquad q_{2,\cos}=kC(t)-sS(t).$$

Here `C(0)=-1/2`, `S(0)=0`. Evaluate `S` near zero with its series
`-t/6+t³/120-t⁵/5040+...`; away from zero use `(sin(t)/t-1)/t` to avoid
forming `t²`. Choose series order and switch points from dtype error checks.
Guard inactive branches against zero division and overflow under JAX selection.

**Numerical work still needed:** phase classification near critical points,
large-argument reduction, cancellation in `c+t/2`, and backend trig differences.
Do not implement cosine as floating-point `sin(x+pi/2)`, or reduce `t` modulo
a period in a quotient denominator. Reducing a large center with naive
float32 `% (2*pi)` is also insufficient. Use conservative derivative/range
fallbacks when phase guards are uncertain, and audit quotient evaluation
separately: a conservative guard cannot repair an inaccurate quotient.

## 3. Quadratic composition without the extra radius powers

**Derived here, also the basic decomposition used by the existing Softplus
secant composer.** For a multivariate input, write

$$u(z)=c+\ell(z)+q(z),\quad \ell=g^Tz,\quad
q=\sum_{i\le j}A_{ij}z_i z_j,\quad v=c+\ell.$$

At each point, take a coefficient witness from the inner enclosure. Define
`Q=q2(c,v)` and `D=(f(v+q)-f(v))/q`, with derivative limits when needed. Then

$$f(u)=f(c)+f'(c)\ell+Q\ell^2+Dq.$$

Consequently the packed output coefficients are

$$B_{ij}=\gamma_{ij}Q g_i g_j+D A_{ij},\qquad
\gamma_{ii}=1,\quad\gamma_{ij}=2\ (i<j).$$

Compute a linear-path range `L` for `v`, and a full-input range `Y` for `u`.
Bound `Q` using §2 over `hull({c},L)`. Bound `D` by
`range(f', hull(L,Y))` via the mean value theorem. Thus

$$|B_{ij}|\le\tfrac12\gamma_{ij}|g_i g_j|
                  +\max|A_{ij}|,$$

independent of radius for fixed inner coefficients. In 1D this is
`|B|<=g²/2+max|A|`. There are no `A²*r²` terms and no generic high-degree
expansion/reduction. The same transfer handles affine inputs with `A=0`.

Reuse quadratic layout extraction and packed assembly from the Softplus
composer where useful. Keep its convexity improvements and monotone-secant
endpoint rule specific to Softplus: sin/cos satisfy neither globally. Sign
changes in `D` and cross monomials belong in common interval arithmetic.
Do not intersect unrelated multivariate coefficient boxes independently.

An optional later improvement bounds the secant directly:
`D_sin(v,w)=cos((v+w)/2)*sinc((w-v)/2)` and
`D_cos(v,w)=-sin((v+w)/2)*sinc((w-v)/2)`.
Start with the derivative-range bound; any tighter version needs a valid
two-argument interval bound, not endpoint sampling.

## 4. Interface and device implementation scope

- Register separate `sin` and `cos` identities and graph bindings for
  `lax.sin_p`/`lax.cos_p`. Share their small numerical core per backend;
  avoid duplicating full primitive/composition implementations.
- Use the existing JAX scalar and composition registries. Register the
  quadratic transfer for the standard path so ordinary `taylor_bounds`
  receives it. Declare degrees/dimensions explicitly; use the existing
  `ANY_DIMENSION` only where implementation supports it.
- Add Warp providers with static factories and the same transfer. Public Warp
  routing currently depends on `softplus_cheap`, including batched dispatch;
  replace that eligibility gate with provider/capability resolution. A direct
  kernel registration alone is not public sin/cos support.
- Keep degree/function/dtype/layout selection in Python. The fused path loads
  one inner polynomial, computes scalar ranges and coefficients in one thread,
  and stores the output once. No per-period loops, iterative solves, global
  intermediate arrays, or extra launches for scalar preparation/composition.
- Keep representation codecs and interval operations in their existing common
  layers. Separate native-JAX fixed coefficients/JVP agreement from the real
  identities above. Reuse the established Warp native-coefficient conventions.
- First support degree 1 and specialized degree 2; target Warp dimensions 1–3
  with explicit capabilities. Degree 1 composes the scalar secant interval
  with the inner linear interval coefficients; `|q1|<=1` introduces no new
  radius powers. Degree 3 needs its own transfer derivation before
  it can carry the same growth promise. Do not silently use generic cubic
  composition and advertise it as solving this issue.

## 5. If bounded evaluated width is also required

Preserve the polynomial, but separately carry a valid value range `J` and
evaluate `F(z) ∩ J`. For a sin/cos node, compute `J=range_f(Y)⊆[-1,1]`.
This is an intersection of enclosures of the same value, not clipping the
top coefficient or introducing an additive polynomial remainder.

The current `IntermediateEnclosure.trust_region` field can represent such a
range, but ordinary and fused propagation currently return intermediates
without it. `TaylorBounds.__call__` evaluates only the polynomial. Reusing the
field therefore requires deliberate end-to-end work:

1. Maintain ranges through supported graph rules, shape changes and batching;
   intersect with polynomial-derived ranges where helpful. Feed the resulting
   input range to the next activation.
2. Preserve the output range in the bounds result and define point evaluation
   as its intersection with polynomial evaluation, while retaining access to
   the raw polynomial. This changes the returned bound functions into
   intersections, which are no longer themselves single polynomials.
3. For affine layers, propagate `W*J+b` using signed interval arithmetic and
   existing matmul support. The `[-1,1]` cap applies at trigonometric nodes;
   an arbitrary downstream affine output need not lie in that interval.

This is a separate architectural step. It can add range state, memory traffic,
and matrix work; it is not free fusion overhead. Measure it separately and
do not make it an implicit dependency of the coefficient-growth fix.

## 6. Implementation order and acceptance

1. **JAX scalar helpers and providers.** Implement periodic ranges, stable
   quotients and guarded sharp selection. Extend the existing TOML profiles
   and shared reference functions, not a new test framework. Include zero,
   quadrant boundaries, reflected-center cases, critical-point neighbors,
   narrow/one-period/many-period intervals, and large translated centers.
2. **JAX quadratic transfer and public routing.** Reuse the composition tests
   for both functions and dimensions. Sweep radius with fixed `g,A`; check the
   coefficient bound from §3 separately from evaluated polynomial width.
   Cover signed cross terms, interval `A`, `g=0`, `A=0`, and sin–affine–cos
   graphs. Keep degree-1 behavior covered by the same public tests.
3. **Warp port and integration.** Run the same configured points for f32/f64
   and both storage forms, direct/fused/unfused and public batched paths.
   Inspect generated code for extra launches, scratch storage, register use,
   and spills; measure compile time and steady-state runtime separately.
   Static dispatch alone is not evidence of zero GPU overhead.
4. **Range intersection, if selected.** Verify that ranges survive every
   supported propagation path and report its extra cost separately. Include
   the §1 lower-bound examples to distinguish raw polynomial width from the
   intersected bound. Handle contradictory intersections visibly.

Sharpness assertions apply only where the selected theorem promises it;
fallback cases still require containment. Check mathematical values and
native JAX forward/JVP contracts separately. Retain the existing exact-pass,
up-to-4-output-ULP xfail, larger-miss failure policy. Rounded periodic
translations need a reference at the actual stored input, not bitwise equality
with the original phase. No unexplained coefficient padding.

**Evidence so far:** inspected the cited local PDFs and current routing,
Softplus transfer, and range fields. Temporary 110-digit diagnostics passed
528 quotient/transfer checks and 3,636 samples of translated Theorem 2
candidate hulls. These support the algebra; they do not certify production
floating-point containment, GPU performance, or global periodic sharpness.

[S]: ../algo_papers/sharp_taylor_polynomial_enclosures.pdf
[A]: ../algo_papers/autobounds.pdf
