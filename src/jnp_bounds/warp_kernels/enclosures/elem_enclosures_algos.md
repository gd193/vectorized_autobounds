# Elementary Enclosure Algorithms

This document describes the mathematical algorithms and sampling strategies used in `elementwise_enclosures.py` to produce Taylor enclosures of degrees 1, 2, and 3.

## General Formulation

A Taylor enclosure of degree $k$ for a function $f(x)$ on an interval $I = [l, u]$ with expansion point $x_0 \in I$ is a polynomial $P(x)$ such that:
$$ \forall x \in I, \quad f(x) \in P(x) $$

The enclosures are defined as follows:

- **Degree 1 (Linear)**:
  $$ P_1(x) = f(x_0) + [p_{1,l}, p_{1,u}](x - x_0) $$
- **Degree 2 (Quadratic)**:
  $$ P_2(x) = f(x_0) + f'(x_0)(x - x_0) + [p_{2,l}, p_{2,u}](x - x_0)^2 $$
- **Degree 3 (Cubic)**:
  $$ P_3(x) = f(x_0) + f'(x_0)(x - x_0) + \frac{1}{2}f''(x_0)(x - x_0)^2 + [p_{3,l}, p_{3,u}](x - x_0)^3 $$

The interval coefficients $[p_{k,l}, p_{k,u}]$ are computed by bounding the **Taylor Remainder Ratio**:
$$ r_k(x) = \frac{f(x) - T_{k-1}(x)}{(x - x_0)^k} $$
where $T_{k-1}(x)$ is the Taylor polynomial of degree $k-1$.

---

## Sampling and Safety Strategies

To find sharp and safe bounds $[p_{k,l}, p_{k,u}]$, we evaluate $r_k(x)$ at several strategic points and combine them with a **Hessian Safety Net**.

### 1. Robust Sampling
We evaluate $r_k(x)$ at:
- **Endpoints**: $x=l$ and $x=u$.
- **Center Limit**: $\lim_{x \to x_0} r_k(x) = \frac{f^{(k)}(x_0)}{k!}$.
- **Kinks**: For piecewise functions, we evaluate at the points where the derivative is discontinuous (e.g., $x=0$ for ReLU).
- **Overshoot Points**: For functions transitioning to linear regions (e.g., Sigmoid $\to 1$), we evaluate points where the tangent line at $x_0$ intersects the horizontal/sloped asymptotes.

### 2. Hessian Safety Net
To guarantee safety across the entire interval, we also bound the $k$-th derivative normalized by $k!$:
$$ [hp_l, hp_u] = \left[ \min_{x \in I} \frac{f^{(k)}(x)}{k!}, \max_{x \in I} \frac{f^{(k)}(x)}{k!} \right] $$
This is computed by evaluating the $k$-th derivative at endpoints and its known critical points (maxima/minima of curvature).

---

## Algorithms per Function

### Smooth Functions

#### Sigmoid / Softplus / Swish / GELU
For these functions, we use the **Mixed Sampling + Hessian Net** approach.

- **Degree 1**:
  - Sample $r_1$ at $\{l, u, x_0\}$.
  - Hessian Net: Check $f'(x)$ at $\{l, u\}$ and critical points (e.g., $x=0$ for Sigmoid).
  - Overshoot: Detect transition to $y=0$ or $y=1$.
- **Degree 2 (Sharp)**:
  - For **Softplus, Swish, and GELU**, we implement a specialized theorem: the global extremum of $r_2(x)$ occurs at $-x_0$ (reflected point).
  - $p_{2,u} = r_2(\text{clamp}(-x_0, l, u))$.
  - $p_{2,l} = \min(r_2(l), r_2(u))$.
- **Degree 3**:
  - Full Hessian Net using $f'''(x)/6$.
  - Critical points: Sigmoid $f'''$ extrema at $\pm \text{acosh}(2)$.

#### Exp / Log
Highly monotonic functions.
- **Exp**: Convex and monotonic. $r_k$ is maximized/minimized at endpoints and center.
- **Log**: Concave and monotonic. We use safe clamping near zero to avoid singularities.

### Piecewise Functions

#### ReLU / LeakyReLU / Abs
- **Piecewise Linear**: $f''(x) = 0$ everywhere except at the kink.
- **Kink Handling**: We explicitly sample $r_k(x)$ at $x=0$ (or the equivalent kink).
- **Degree 1**: Perfectly sharp linear enclosure by sampling endpoints and kink.
- **Higher Degrees**: Taylor series breaks down at the kink (infinite remainder). We use the Hessian Net to provide a conservative bound, though safety violations are expected over large intervals.

---

## Detailed Function Breakdown

### 1. Sigmoid
**Formulas**:
- $f(x) = \sigma(x) = \frac{1}{1 + e^{-x}}$
- $f'(x) = \sigma(x)(1 - \sigma(x))$
- $f''(x) = f'(x)(1 - 2\sigma(x))$
- $f'''(x) = f''(x)(1 - 2\sigma(x)) - 2(f'(x))^2$

**Sampling**:
- Ends $\{l, u\}$, Center $\{x_0\}$.
- **Hessian Net**: Extremum of $f''$ at $\pm 1.3169$.
- **Overshoot**: Transitions to $y=0$ ($x \to -\infty$) and $y=1$ ($x \to \infty$).

### 2. Softplus
**Formulas**:
- $f(x) = \ln(1 + e^x)$
- $f'(x) = \sigma(x)$ (Sigmoid)
- $f''(x) = \sigma(x)(1 - \sigma(x))$
- $f'''(x) = \sigma(x)(1 - \sigma(x))(1 - 2\sigma(x))$

**Specialized Sharp Degree 2**:
- Theorem: $r_2(x)$ for Softplus is maximized at $x = -x_0$.
- sampling: $\{l, u, \text{clamp}(-x_0, l, u)\}$.

### 3. Swish / GELU
**Swish formulas**:
- $f(x) = x\sigma(x)$
- $f'(x) = \sigma(x) + x\sigma(x)(1-\sigma(x))$
- $f''(x) = 2\sigma'(x) + x\sigma''(x)$
- $f'''(x) = 3\sigma''(x) + x\sigma'''(x)$

**GELU formulas**:
- $f(x) = x\Phi(x)$, where $\Phi$ is the Gaussian CDF.
- $f'(x) = \Phi(x) + x\phi(x)$
- $f''(x) = \phi(x)(2 - x^2)$
- $f'''(x) = x\phi(x)(x^2 - 4)$

**Specialized Sharp Degree 2**:
- Both functions use the reflection sampling point $x = -x_0$ to capture the symmetry-breaking shift in curvature.

### 4. Hard SiLU
**Implementation**: Piecewise linear approximation of Swish.
- $h(x) = \text{clamp}(\frac{x+3}{6}, 0, 1)$
- $f(x) = x \cdot h(x)$

**Specialized Sharp Degree 2**:
- Like Swish, it uses $r_2(-x_0)$ sampling.
- Explicitly samples linear kinks at $x = \pm 3$.

### 5. Log / Exp
- **Log**: Remainder ratio $r_1, r_2, r_3$ are monotonic. Enclosure is fully determined by endpoints $\{l, u\}$ and center limit $x_0$.
- **Exp**: Fully convex. Enclosure determined by endpoints.

### 6. Piecewise (ReLU / LeakyReLU / Abs)
- **Degree 1**: Exact enclosure by sampling $\{l, u, 0\}$.
- **Degree 2/3**: Enclosures are valid but conservative. The remainder term samples the kink ($r_k(0)$) to ensure safety.
