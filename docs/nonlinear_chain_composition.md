# Degree-two composition in nonlinear chains

`composition_algorithm="specialized"` selects from the shared plan table.
When no specialized rule matches, dispatch selects generic composition.
The purpose is to reduce avoidable nonlinear coefficient growth. Dependence
lost through successive matrix layers remains a separate problem.

## Implemented coverage and remaining work

Here `d` is polynomial degree and `D` is input dimension. The table describes default providers unless a provider ID is specified.

| Degree-two family | Dimension 1 | Dimension 2 and higher |
| --- | --- | --- |
| exp, sigmoid, tanh | Sharp scalar | Path |
| Softplus | Sharp scalar | Shared path in D=2 and D=3 |
| sin, cos, exact GELU, swish | Path by default for Taylor inputs. Native f32 also supports `sin/sharp`, `cos/sharp`, `gelu/sharp`, and `swish/sharp` for their respective primitives. | Path |
| log | Sharp scalar | Path with the centered candidate |
| Reciprocal (native pow, reciprocal and integer power) | Sharp scalar | Rational |
| Other supported powers | Sharp scalar | Centered with inverse map and endpoint curvature when available |

For powers of `u=c+l+q`, let `S` and `Q` be the scalar degree-one and
degree-two remainder ratios centered at `c`, both bounded on the actual input
range. Since `S=f′(c)+Q*(u-c)`, the remainder after the fixed linear term
is `Q*l²+(S+Q*l)*q`. This needs no domain check on the auxiliary value
`c+l`. Each native spelling retains its scalar domain restrictions.
For multivariate composition, positive noninteger powers also bound the inverse-map residual and the
remainders at the two endpoint curvatures of the inner quadratic. Each
candidate replaces the current box when it is finite and its extent-weighted
width is strictly smaller. Ties keep the current box. A finite candidate can
also replace a non-finite current box. The fused kernel evaluates the requested
image and all applicable candidates in one launch.

### Compile-time input specialization

The standalone scalar kernel takes a center and an absolute `Interval<T>`.
The primitive may provide `domain_center` and `scalar_quadratic` hooks,
selected by C++ `requires` expressions. The resulting coefficients are in
powers of the offset from the center.

For composition, `CoeffReader` deduces the inner form from the stored rows.
The requested output degree is independent of that form.

| Stored input | Register form | Consequence |
| --- | --- | --- |
| Fixed constant or affine prefix, no interval rows | `Form::Affine` | Store the center and gradient. Missing gradient entries are zero. |
| Higher fixed terms or any interval rows | `Form::Taylor` | Preserve all coefficients, promoting fixed terms at the output degree to point intervals. |

Bias preserves the form. Above degree one, scaling and sums or differences
of affine inputs stay affine. At degree one the slopes themselves require
outward interval arithmetic. Products and nonlinear compositions return the
working Taylor layout. No lane inspects coefficient values to choose a form.
For a one-dimensional affine input `c+s*z`, the specialized degree-two
kernel uses the standalone quadratic remainder on the admitted interval
`U = (c+s*X) intersect Y`. It scales the coefficient interval by `s` twice
with outward rounding. This follows by substituting `t=s*z` into the
normalized remainder. The native jet supplies the fixed rows and the same
`U` determines the image. For large integer powers whose standalone rule bounds the derivative
image, the specialized kernel keeps the sharper divided-difference search.
Other affine inputs instantiate no quadratic search.

A constant input gives a zero top coefficient on a valid domain. A point
offset box retains the local Taylor limit. For a nonconstant affine input
on a nontrivial box, a restriction admitting only the center leaves no
nonzero witness and the top is NaN. For general quadratic inputs the
center limit contributes only from feasible sides. With zero slope, a
clip at the center can restrict the sign of the quadratic coefficient.

Multivariate affine paths omit the inherited quadratic term and its
secant at compile time.

The product plan uses the sum of the operand degrees as its maximum source
degree. For example, at order two an affine times an affine has no terms to
reduce. An affine times a quadratic needs cubic terms, and two quadratics
need quartics. The plan retains the same summation order for every surviving
term and pads higher requested output rows with zeros.

Softplus has a scalar cubic transfer in D=1. Other supported degree-one and
degree-three cases use generic composition. Approximate GELU follows its
tanh graph.

## Mathematical contract and transfer

Let `z=x-x0` on an offset box containing zero, and write the inner enclosure as
`u=c+l+q`, where `l=g.z` and `q=sum(i<=j, A_ij*z_i*z_j)`. Constant and linear
coefficients are fixed floating-point values; only degree two is interval-valued.
An independent interval `Y` may further restrict the actual target:
`u(z) in P(z) intersect Y`. It need not enclose every fictitious member of P.
This follows AutoBound §2.2 Definition 4, multivariate Definition 10, and §2.3.2;
see [the paper](../algo_papers/autobounds.pdf). Exact-real identities below do
not establish containment of a separately rounded native computation.

For `v=c+l`, define the continuous remainder ratio and secant

```
R_c(v) = (f(v)-f(c)-f'(c)*(v-c))/(v-c)^2,  R_c(c)=f''(c)/2
S(v,u) = (f(u)-f(v))/(u-v),               S(v,v)=f'(v)
f(u) = f(c) + f'(c)*l + R_c(v)*l^2 + S(v,u)*q
B_ij = gamma_ij*Q*g_i*g_j + S*A_ij,      gamma_ii=1, gamma_ij=2 (i<j)
```

Bound Q over the linear path `V=range(c+l)` and S between V and the actual
range `U=range(P) intersect Y`. Packing `l^2` gives the output interval quadratic
coefficients B. This proof applies pointwise to admitted coefficient witnesses;
it does not require a single fixed quadratic witness across the domain.

For 2D and 3D Softplus, `SharedPath` scales each axis by its maximum absolute
offset and fits one shared coefficient per mixed monomial with interval diagonals.
In these coordinates write the quadratic as `xᵀ A x ± |x|ᵀ S |x|`, with
half the mixed monomial coefficients in the symmetric matrices.
For `p=f′(c)`, `s=gᵀx` and `alpha=(2p-1)/6`, the cubic term of the
midpoint composition is `p(1-p) s xᵀ(A-alpha ggᵀ)x`.

The scalar stage selects either `w=s` or `w=s+alpha s²` before evaluating
the two endpoint ratios. With `K(w)=f(c+w)-f(c)-p w`, the exact identity is

```
f(u) - f(c) - p s = p (w-s) + K(w) + S(c+w,u) (u-c-w).
```

The parabolic reference keeps the cubic cancellation in the residual.
Its ratio `K(w)/s²` has maximum `p(1-p)/2` at the center and minimum
at an endpoint or the first return to zero. The selector uses a sufficient
width test against both convex path candidates, assuming every input slice
meets the supplied range. The image uses the admitted range U in either case.

The fit transfers mixed uncertainty to both diagonals using
`2|xy| <= x²+y²`. In 2D, ten correlation bisections project the shared mixed
entry, then a scalar crossing determines the lower tangent weight.
Each side uses the minimum-trace diagonal dominating both slope endpoints.
In 3D, the seed fit minimizes a piecewise linear width bound in the lower
tangent weight. Each mixed monomial contributes one breakpoint. The fit
takes the midpoint of the two mixed centers after weighting the lower one.
For each side it evaluates both endpoint slopes, charging the absolute
mixed residuals to the corresponding diagonal rows. When the three
residual signs multiply to −1, subtracting the smallest residual magnitude
from each row preserves the bound by splitting off a rank-one positive
semidefinite matrix. The kernel stops at this fit without Newton iterations.

Affine inputs use the closed form at unit weight. Coefficients on zero-extent axes contribute zero.
For point inputs with `A=alpha ggᵀ` on centered rectangles, restriction to the
signed gradient corner direction attains the width of the fit in real arithmetic.
General inputs can have excess width. Floating-point rounding can cause
containment misses, particularly when large terms cancel.

Multivariate exp/log use existing scalar remainder/secant routines. Exp secants increase in
both arguments, so use the lower/lower and upper/upper endpoint pairs; log
secants decrease, reversing the bounds. At zero gradient only the
center-to-actual secant is needed. Log requires both U and the auxiliary V to
be positive: a positive actual quadratic alone does not certify this path.
For example `1+2z+2z^2` is positive on [-1,1], but `1+2z` crosses zero.

The implementation preserves native constant/JVP coefficients independently of
log's domain mask. Invalid domains or unsafe finite-normal arithmetic yield
NaN top coefficients. Subnormal inputs are outside the expected accuracy domain.
The stored fixed terms and arithmetic guards are not an exact-rounding proof.

Existing activation transfers use the same assembly with a derivative bound
on `hull(V,U)`. SiLU/GELU additionally use
`S in [0,1]+V*[0,K]`, where K bounds the derivative of their sigmoid/CDF gate,
and intersect it with the derivative bound. These intervals bound the same
scalar secant; intersecting unrelated multivariate coefficient boxes is invalid.
Softplus retains its stronger scalar refinement. For scalar reciprocal the
existing composer bounds the rational residual
`(g^2-c*a+g*a*z)/(c^2*(c+g*z+a*z^2))` at endpoints/stationary points over a
sign-consistent full family; it must not be replaced by the weaker shared rule.
For D>=2 reciprocal uses the same rational identity in packed form:
`B_ij=(gamma_ij*g_i*g_j+(L-c)*A_ij)/(c^2*U)`, with `L=range(l)`.
Keep the numerator combined. Only actual U must stay on c's nonzero sign
branch; auxiliary `c+L` may cross zero. At zero gradient use `B=-A/(c*U)`.
Fixed native terms are preserved when interval tops are invalid. Intermediate
underflow can trigger the finite-normal guard even with normal inputs; this
remains a numerical limitation, not evidence of coefficient-width blowup.

## Why the independent value range matters

The transfer avoids generic expansion's explicit products involving `q^2`.
Inherited top coefficients enter linearly, but exp's secant can still grow
exponentially when coefficient boxing invents large positive arguments.
Independent actual-value ranges prevent those fictitious arguments from
controlling the next composition. Generic composition receives the same ranges
in matched comparisons; there is no universal narrower-than-generic guarantee.

For `h(u)=a*(1-exp(u))`, `0<a<1`, center zero and affine initial input,
actual ranges have upper bound at most a after one step and
`g_k=(-a)^k*g_0`. Once the linear upper bound is at most a, the exact-real
inherited-coefficient multiplier is bounded by `a*exp(a)`. If this is below one,
coefficient magnitudes decay under the corresponding contracting recurrence.
Computed interval bounds and floating-point guards require separate validation.
This argument covers the tested a=1/4 and a=1/2 controls, not arbitrary networks.

The explored cheap diagonal-dominance range certificate (formerly “C7”) only
certifies some quadratic families. Even exact full-family ranges cannot recover
lost coefficient dependence. It is not part of the production exp/log composer.
Alternative centered transfers and diagonal curvature-uncertainty allocation
also remain research variants; their derivations are in the archive below.

## Implementation and validation

[Dispatch](../src/jnp_bounds/primitives/dispatch.py) selects the provider and
algorithm for each composition. [Native composition](../src/jnp_bounds/native/include/jnp/composition/)
runs the same register functions on CPU and CUDA. The inner polynomial uses
offset coordinates. Its natural range intersects the supplied argument range
once. Primitives with an image rule evaluate it on the admitted interval. Other
configurations bound the output polynomial over the offset box. The
launcher stores that image only when requested. Unrestricted transfers can
omit unused range calculations.

Generic composition reduces powers stepwise. For degree three, quadratic
coefficients combine the scaled inner quadratic and products of gradients.
Cross terms have multiplicity two. Compare cancellation errors against
the magnitudes of both contributions as well as output ULPs.

The [tests](../tests/README.md) check mathematical quotients, fixed terms,
restricted inputs, codecs, batching, and embedding in another native kernel.
Sampling alone cannot certify containment.

### Historical measurements

The degree-two cancellation witness `h(x)=.25-.25*exp(x)` used center zero,
X=[-.1,.1] and x=.1/128. Earlier implementations missed the native f32 output
`-0.00019538402557373047` by **2.2846506908535957e-9 (157 output ULPs)**.
The f64 check passed.

A matched production replay used degree two, D=3, initial `(z0-z1+z2)/3`,
z in [-2,2]^3, and repeated `.5-.5*exp(u)`, with identical value ranges for both
algorithms. Generic first became nonfinite at steps 11/14 in f32/f64;
specialized reached its f32 arithmetic guard at 62 and stayed finite through
64 in f64. Its first sampled native miss above four ULPs occurred at steps
21/50. Later finite widths are diagnostics, not accepted native enclosures.
First-miss depths depend on samples and compilation context.

## Evidence archive

Paths below are relative to the external `autobounds-composition-degree2` artifact archive.

- Full pre-condensation notes (`notes-condensation-2026-11-15/full-notes.md`): derivations, assignments, reviews, prototypes, cost tables and historical results. Historical “not implemented” statements describe their dated snapshots.
- Current cleanup validation (`trim-2026-11-15/validation.json`): source hashes, before/after patches and adjacent test logs.
- Production replay (`production-exp-log-2026-11-15`): matched-chain measurements and reproduction script.
- Multivariate reciprocal derivation (`reciprocal-derivation-2026-11-15/report.md`): rational transfer proof, prototype chain evidence and arithmetic limitations; prototype measurements are not integrated-kernel benchmarks.
- Reciprocal production validation (`production-reciprocal-2026-11-15/validation.json`): fused-kernel checks, independent review, matched chain replay and outstanding numerical limitations.
- Independent repair review (`astra-failure-mode-2026-11-15/independent_review/report.md`): exact-real assumptions and numerical limitations. The original requested Argon derivation review did not run because of a provider tool-schema error; Astra reviews do not substitute for it.

Replays must set `PYTHONPATH` to this checkout's `src`; the environment's editable
install can resolve an older checkout. Preserve the distinction between setup,
compilation and steady-state execution when extending the measurements.

## Evidence: transfer variant ablation (2026-11)

Checkout `b0a39b6` used degree-two monomial enclosures centered at offset zero,
with coefficient-first endpoint storage in float32 and float64. Each cell
included 96 seeded mixed quadratics with asymmetric boxes at nominal
half-extents 0.03, 0.35 and 2.5, plus applicable scalar profiles. Width and
sampled containment used JAX CPU JIT with native float64 outer references.
The historical GPU spot checks used the retired implementation on an NVIDIA A40.

The ratios below divide the ablated sum of packed coefficient widths by the
original sum for finite pairs. The median and p90 come from the cell with the
highest p90. The maximum is across cells.

| Ablation | Median | p90 | Max | Decision |
|---|---:|---:|---:|---|
| 1D Softplus, T1 alone | 1 | 1.0270 | 3.3760 | Keep scalar formula |
| Multivariate Softplus, T1 alone | 1 | 1.1747 | 4.5115 | Historical comparison before SharedPath |
| Power without inverse map | 1 | 1.1602 | 1.9437 | Keep inverse map |
| Power without endpoint curvature | 1.0129 | 1.4343 | 8.3119 | Keep endpoint curvature |
| Power without either alternative | 1.0039 | 1.6069 | 8.3119 | Keep both |
| Integer square, plain T2 | ≈1 | 1.000017 | 1.000042 | Use T2, rounding-scale width change |
| Odd native integer power, plain T2 | 1 | 1 | 1 | Keep fallback, which saved 128 finite lanes |
| 1D reciprocal, T3 alone | 1.0022 | 1.4316 | 3.1319 | Keep stationary-point extrema |
| Log, T2 with library hooks | ≈1 | 1.0552 | 1.2551 | Keep positive-path T1 |

In no-mixing Softplus chains, the maximum width ratios across recorded depths
were 1.06464×, 1.00845× and 1.00562× for dimensions 1, 2 and 3. By depth 32
all three were below 1.00007×. Both paths had sampled misses above four ULPs
against the native reference.

For `P(z)=3+5z+8z²` on `[-1,1]` and supplied range `[71/32,16]`,
intersecting the polynomial range and then taking the hull with the center
gave about 0.4953× the width of the old JAX hull policy. The shared native implementation uses the
intersection policy.


### Candidate selection

JAX composition scores each candidate top box by its extent-weighted total
width, `sum(width(I_alpha) * max_X |z**alpha|)`. This sum bounds the pointwise
width contribution of the entire top block on the trust region. A candidate
can improve that bound by narrowing some coefficients while widening another.
The selector compares whole boxes in declared order. A finite candidate wins
when its score is strictly lower or the current box is non-finite. Equal
scores retain the earlier box.

The JAX parts node computes the monomial weights once. It normalizes axis
extents by the largest extent, matching the Phase 1 multivariate Softplus
score. For a homogeneous top block this scales every weight by the same
positive factor when the trust region has a nonzero extent.

For 1D cubic Softplus, the elemental remainder uses the hull of the center
and the admitted range. Actual arguments belong to `range(P) ∩ Y`, so taking
the intersection in `parts` can narrow the cubic enclosure. A Phase 1 golden
lane had a new-to-old score ratio of 0.912399.
