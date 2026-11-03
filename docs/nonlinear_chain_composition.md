# Degree-two composition in nonlinear chains

`composition_algorithm="specialized"` selects existing Softplus cheap
composition, quadratic transfers for sin/cos, tanh, sigmoid, SiLU and exact
GELU, and sharp local 1D reciprocal composition. Defaults and other algorithm
names are unchanged. Unsupported primitive parameters, degrees or dimensions
use generic composition through the existing provider dispatch.

```python
from jnp_bounds.autobounds import taylor_bounds

build = taylor_bounds(
    lambda x: 1 / x,
    2,
    composition_algorithm="specialized",
    composition_implementation="warp_fused",  # or "jax", "warp"
)
```

The aim is to prevent avoidable coefficient amplification through repeated
nonlinearities. Dependence lost through successive matrix layers is a separate
problem. The state still has fixed constant/linear coefficients and interval
quadratic coefficients; it carries no additive remainder or dependency history.

## Shared quadratic transfer

Write the inner enclosure as `u=c+l+q`, with `l=g.z` and
`q=sum(i<=j, A_ij*z_i*z_j)`. For each pointwise coefficient witness,

```
v = c+l
f(u) = f(c) + f'(c)*l + Q*l² + D*q
B_ij = gamma_ij*Q*g_i*g_j + D*A_ij
gamma_ii = 1; gamma_ij = 2 for i<j
```

Q is the normalized quadratic remainder on `hull({c}, range(v))`.
D is the secant from v to u, bounded by the derivative range on
`hull(range(v), range(u))`; coincident endpoints use the derivative limit.
This is an exact-real derivation, not a floating-point rounding guarantee.
See the [original sin/cos derivation](sincos_enclosure_plan.md#3-quadratic-composition-without-the-extra-radius-powers).

For `|f_k'|<=L_k`, `|f_k''|/2<=C_k` on these paths and
`a_k,ij=max(abs(A_k,ij))`,

```
g_(k+1) = f_k'(c_k)*g_k
a_(k+1),ij <= L_k*a_k,ij + C_k*gamma_ij*abs(g_k,i*g_k,j).
```

Inherited coefficients enter linearly rather than being repeatedly squared
by expansion and degree reduction. With uniform L,C and
`G=gamma_ij*abs(g_0,i*g_0,j)`,

```
a_n <= L^n*a_0 + C*G*sum(k=0..n-1, L^(n-1-k)*L^(2k)).
```

For L=1 this is `a_0+n*C*G`; for 0<L<1 it tends to zero. For L>1,
exponential amplification remains possible. These bound coefficient magnitude;
width is at most twice that envelope, and evaluation adds monomial factors.

| Function | Global L | Global C |
| --- | ---: | ---: |
| Softplus | 1 | 1/8 |
| tanh | 1 | 2/(3 sqrt(3)) |
| sigmoid | 1/4 | 1/(12 sqrt(3)) |
| SiLU / swish | approximately 1.09983932013 | 1/4 |
| exact GELU | approximately 1.12890414519 | 1/sqrt(2 pi) |

JAX shares assembly in `jax_enclosures/primitives/_composition.py`; Warp uses
`warp_kernels/common/composition.py`. Primitive callbacks supply derivative
ranges, including all relevant interior extrema. Softplus retains its separate
1D convexity refinement and multidimensional whole-box selection. Intersecting
unrelated multivariate coefficient boxes coefficientwise is not justified.
The transfer supports arbitrary positive dimensions in JAX and dimensions 1–3
in Warp. Exp, log and other powers remain generic: their path-dependent
slopes or artificial-path domain restrictions need additional treatment.

## SiLU/GELU secant refinement

Both functions have `f(x)=x*h(x)`, with `0<=h<=1` and `0<=h'<=K`.
Use K=1/4 for sigmoid (SiLU) and K=1/sqrt(2 pi) for the Gaussian CDF (GELU).
The known linear endpoint gives

```
D_f(u,v) = h(u) + v*D_h(u,v)
D_f(u,v) in [0,1] + V*[0,K],  V=range(c+l).
```

Intersect this with the derivative range: both bound the same scalar secant.
The optional callback is supplied only by SiLU/GELU. Negative secants remain
possible; positive-tail slopes must not be assumed contractive. For
`b_k=max(abs(c_k+g_k.z))`,

```
a_(k+1),ij <= (1+K*b_k)*a_k,ij + C*gamma_ij*abs(g_k,i*g_k,j).
```

If the sums of b_k and gradient products are finite, coefficients remain
bounded because `prod(1+K*b_k)<=exp(K*sum(b_k))`. Unscaled SiLU/GELU chains,
including arbitrary mixtures of the two, satisfy this for every finite center
and box: centers converge to zero and derivatives approach 1/2. This exact-real
result excludes arbitrary gains/biases and does not force widths to vanish.

JAX deliberately adds the constant interval last:
`ia.add(ia.multiply(linear, slope), gate)`. Reversing the equivalent expression
lost small positive rounding residuals under XLA in normal-domain audits.
Contradictory or NaN secant intersections propagate NaN in both backends.
Subnormal secant/product cases remain outside the expected accuracy domain.

## Reciprocal: sharp local bounds and their limit

For `u=c+g*z+a*z²` on a sign-consistent family excluding zero,

```
B(a,z) = (g²-c*a+g*a*z)/(c²*(c+g*z+a*z²))
dB/da = -1/u²
z1 = -g/a;          B(a,z1) = -a/c²
z2 = 2*c/g-g/a;     B(a,z2) = a*g²/(c²*(4*a*c-g²))
```

The lower bound uses a_upper; the upper uses a_lower. Each needs two domain
endpoints and one relevant stationary point: z1 for the lower and z2 for the
upper when c>0, with roles swapped for c<0. Zero a/g have separate limits.
Quadratic endpoints and possible vertices certify the full family range;
separately boxing linear and quadratic terms would lose that domain information.
Interval guards include uncertain boundary candidates. Unresolved stationary
values use a checked rational fallback over the certified family range.

This is implemented by the existing pow provider for degree two, one input
dimension, float32/64, and affine or interval-quadratic inputs. Static
`exponent=-1, native="reciprocal"` preserves the native forward/JVP of `1/x`,
`x**-1` and `jnp.reciprocal`; `native="pow"` preserves `x**-1.0`, which can
round differently. Other parameters use generic composition. Parameter values
are decided during setup and belong to existing cache keys. There is no
general division rule or inverse-pair graph rewrite.

Finite input coefficients are insufficient for safe intermediate arithmetic.
For example, c=g=1e200 in float64 (1e20 in float32) previously produced a false
zero remainder after square overflow/underflow and interval `0*inf` handling.
Shared interval helpers now check required products, reciprocals, cancellations
and normal-or-zero results; the composer also checks raw square scales and
native fixed terms. Unsafe arithmetic, poles or unresolved domains yield
**NaN top coefficients**, retaining native fixed terms. A rational fallback
must pass its own checks. These are targeted safeguards, not a rounding proof
for every compiler context; they introduce no heuristic padding.

Sharp local composition cannot restore dependence discarded by earlier boxes.
For `u0=1+z`, `z in [-1/2,1/2]`, the first sharp reciprocal is
`1-z+[2/3,2]*z²`. At z=1/2 the admitted witness a=2 forces the next top
coefficient to include -2. The second universal box is exactly [-2,2/5],
admitting `1+z-2*z²`, which reaches zero at z=-1/2. A finite third reciprocal
cannot enclose this family, although the actual twice-composed function is
the identity. The coefficient forced at one point has been reused at another.

| Initial interval, center 1 | Generic | Two-path | Direct rational | Sharp local |
| --- | ---: | ---: | ---: | ---: |
| [0.5,1.5] | 3 | 3 | 3 | 3 |
| [0.9,1.1] | 18 | 19 | 23 | 25 |

Entries are first nonfinite depths; the narrow-box depths are high-precision
numerical evidence. Production regressions reproduce sharp-local depths 3/25.
Additional value constraints or inverse cancellation would require an explicit
change of state or semantics and are outside this implementation.

## Validation and measured cost

Permanent regressions live in the existing composition, protocol, interval and
public integration suites. They cover dtypes, eager/JIT and JAX/Warp execution,
multivariate layouts, native spellings/JVPs, invalid arithmetic, cache/fallback
contracts and depth failure. Public tests include five distinct query boxes
with three shifted outputs; they also cover the affine-add broadcasting repair
that preserves the coefficient axis while broadcasting data axes.

Native JAX forward evaluation and forward-mode AD are the rounded reference,
matched to compilation context. Exact containment passes, misses of at most
four output ULPs xfail, and larger misses fail. Sampling is evidence, not proof.
The earlier mixed Softplus/sigmoid depth-32 probe had a one-output-ULP miss;
subnormal secant audits had tiny absolute but large ULP misses. Neither was
hidden by tolerance changes.

For c=0.3, g=1, zero initial quadratic uncertainty and z in [-4,4], generic
Softplus/tanh/SiLU/GELU reached nonfinite checkpoints by depth 16 in float64;
the transfers stayed finite through 32. Sigmoid already contracted generically.
At depth 128 the SiLU/GELU refinement reduced coefficient widths from
68,340 / 3,726,364 to 0.63366815 / 1.58882805. Refined widths plateau rather
than vanish. JAX and both Warp modes agree closely; float32 drifts slightly.

Independent reciprocal auditing covered 2,088 high-precision families with no
containment misses. Maximum relative excess coefficient width was 1.49e-5
(float32) / 2.02e-14 (float64); outward rounding sacrifices exact sharpness.
Native scalar coefficients were audited at 512 signed centers per configuration.
Full-JIT unsafe-scale tests verify visible failure and native fixed coefficients.

Final guarded fused reciprocal timings on one A40 used 4,096 outputs,
c in [0.8,1.2], g=1, A=[-0.2,0.3], z in [-0.1,0.1]. Alternating warmed,
host-synchronized calls include Python/launch overhead:

| Dtype | Generic | Specialized | Specialized registers |
| --- | ---: | ---: | ---: |
| float32 | 207.0 microseconds | 224.7 microseconds | 47 |
| float64 | 230.2 microseconds | 464.5 microseconds | 76 |

Maximum coefficient width fell from 1.5306 to 1.2745. Both kernels use one
FFI launch, zero local-memory bytes/spills, and eliminate unused scalar top
work; unfused composition retains two launches. Fresh Warp setup/compilation
was 3.62–3.65 seconds, JAX lowering/compilation 30–32 milliseconds, and first
execution 1.13–1.59 milliseconds. Arithmetic checks have substantial cost;
this selector offers narrower bounds, not a general speedup.

Full research history, commands, audits and performance data are retained under
`/local00/bioinf/volkmann/autobounds-composition-chains/`: the pre-consolidation
report is `cleanup/before-files/docs/nonlinear_chain_composition.md`, activation
audits are in `remaining-growth/`, and final reciprocal evidence is in
`reciprocal/production-warp-{oracle,cost-final}.json` and
`reciprocal-production/validation-summary.json`.
