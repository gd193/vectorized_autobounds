# Certified Polynomial Enclosures for the Sigmoid Activation Function: A Numerical Analysis

## 1. Introduction and Problem Statement

Generating tight, certified upper and lower bounding polynomials for non-linear activation functions is a critical operation in formal verification and verified training of neural networks. For a given trust region $[a, b]$ and expansion center $x_0 \in [a, b]$, the objective is to determine bounding coefficients $p_{kL}$ and $p_{kU}$ such that the order-$k$ Taylor remainder is strictly bounded:

$$p_{kL}(x - x_0)^{k+1} \le f(x) - P_k(x) \le p_{kU}(x - x_0)^{k+1} \quad \forall x \in [a, b]$$

where $f(x) = \sigma(x) = \frac{1}{1 + e^{-x}}$, and $P_k(x)$ is the degree-$k$ Taylor polynomial expanded at $x_0$.

Unlike smooth functions with even-symmetric second derivatives (such as Gaussian Error Linear Units), the Sigmoid function's second derivative is odd-symmetric. This breaks the symmetric anchor condition, causing the absolute extrema of the approximation error to shift dynamically with $x_0$. This document details two primary mathematical frameworks to evaluate the requisite bounding coefficients, alongside their numerical stability and GPU (SIMT) computational profiles.

### 1.1 Notation

Throughout this document, $r_k(x)$ denotes the *secant ratio* of the remainder:

$$r_k(x) = \frac{\sigma(x) - P_k(x)}{(x - x_0)^{k+1}}$$

This is the function whose global extrema over $[a, b]$ yield the bounding coefficients $p_{kL}$ and $p_{kU}$. It should not be confused with the remainder itself, $R_k(x) = \sigma(x) - P_k(x)$. When the Lagrange form of the remainder is invoked (Method A), we have the identity $r_k(x) = \sigma^{(k+1)}(c)/\!(k+1)!$ for some $c$ between $x_0$ and $x$.

---

## 2. Method A: Global Derivative Bounding (Lagrange Remainder)

The most computationally efficient method to bound the remainder relies on Taylor's Theorem with the Lagrange form of the remainder. For any $x \in [a, b]$, there exists a $c$ between $x_0$ and $x$ such that:

$$r_k(x) = \frac{\sigma^{(k+1)}(c)}{(k+1)!}$$

Consequently, valid bounds can be established by finding the global extrema of $\sigma^{(k+1)}(x) / (k+1)!$ over the interval $[a, b]$.

### 2.1 Analytical Extrema Constraints

The global bounds are determined by evaluating $\sigma^{(k+1)}(x) / (k+1)!$ at the interval boundaries $a$ and $b$, as well as at the analytical roots of the $(k+2)$-th derivative, provided those roots lie within $[a, b]$.

**Degree 1 ($k=1$): Derivation of critical points.** Bounds require the extrema of $\sigma''(x)$, which occur at roots of $\sigma'''(x) = 0$. Writing $s = \sigma(x)$, the relevant derivatives are:

$$\sigma'(x) = s(1-s), \qquad \sigma''(x) = s(1-s)(1-2s)$$
$$\sigma'''(x) = s(1-s)(1-6s+6s^2)$$

Setting $\sigma'''(x) = 0$ and discarding the factors $s$ and $(1-s)$ (which are nonzero for finite $x$), we solve the quadratic $6s^2 - 6s + 1 = 0$, giving $s = (3 \pm \sqrt{3})/6$. Inverting $\sigma(x) = s$ yields $x = -\ln(1/s - 1)$. Substituting and simplifying:

$$x = \pm \ln(2 + \sqrt{3}) = \pm \operatorname{arcosh}(2) \approx \pm 1.316957$$

**Degree 2 ($k=2$):** Bounds require the extrema of $\sigma'''(x)$. The roots of $\sigma^{(4)}(x) = 0$ occur at:

$$x = 0.0 \quad \text{and} \quad x \approx \pm 2.292431$$

The root at $x = 0$ follows from the odd symmetry of $\sigma'''(x)$. The remaining roots are obtained numerically from the quartic in $s$.

**Degree 3 ($k=3$):** Bounds require the extrema of $\sigma^{(4)}(x)$. The roots of $\sigma^{(5)}(x) = 0$ are obtained numerically:

$$x \approx \pm 1.054402 \quad \text{and} \quad x \approx \pm 3.250525$$

### 2.2 Computational Profile

**Advantages:** This method executes in $O(1)$ time. It requires evaluating the derivative function at a small, fixed number of points (boundaries plus applicable analytical roots). It is entirely free of iterative branching, making it highly optimal for GPU Warp scheduling.

**Limitations:** The resulting bounds are rigorously valid but often over-approximate the error ("loose bounds"). Because this method applies the theoretical maximum curvature over the entire interval, it generates suboptimal enclosures for large interval widths.

---

## 3. Method B: Exact Secant Ratio Optimization

To achieve the tightest mathematically possible bounds, one must optimize the secant ratio $r_k(x)$ directly over the interval $[a, b]$. The absolute maximum and minimum of $r_k(x)$ occur either at the boundaries $a, b$, or at the roots of its first derivative, $r_k'(x) = 0$.

Using $k = 2$ as a representative example, applying the quotient rule yields:

$$r_2'(x) = \frac{(x-x_0)[\sigma'(x) - \sigma'(x_0)] - 2[\sigma(x) - \sigma(x_0) - \sigma'(x_0)(x - x_0)]}{(x-x_0)^3}$$

Note that the numerator subtracts $P_1(x) = \sigma(x_0) + \sigma'(x_0)(x - x_0)$, the degree-1 Taylor polynomial, from $\sigma(x)$. This is correct: the secant ratio for $k = 2$ divides the degree-2 remainder $\sigma(x) - P_2(x)$ by $(x - x_0)^3$, and differentiation via the quotient rule reduces the Taylor content in the numerator by one degree.

Because setting $r_k'(x) = 0$ produces a transcendental equation involving both polynomials and exponentials, closed-form algebraic solutions do not exist. Numerical root-finding methods are strictly required.

To avoid computing the unstable $1/(x-x_0)^3$ term during root-finding, we define the target function $g(x)$ as the numerator:

$$g(x) = (x-x_0)[\sigma'(x) - \sigma'(x_0)] - 2[\sigma(x) - P_1(x)]$$

Roots of $g(x) = 0$ correspond exactly to the local extrema of $r_2(x)$.

### 3.1 Unconstrained Newton-Raphson Method

Applying standard Newton-Raphson iteration $x_{n+1} = x_n - g(x_n)/g'(x_n)$ introduces two severe numerical failure modes:

**1. Spurious roots of high multiplicity.** By discarding the $(x-x_0)^3$ denominator, the function $g(x)$ artificially possesses a root of multiplicity 3 at $x = x_0$. (This can be verified by Taylor-expanding $g(x)$ about $x_0$: the leading nonzero term is proportional to $(x - x_0)^3$.) If initialized near $x_0$, the Newton solver experiences an overwhelming basin of attraction toward $x_0$, converging linearly with a step ratio of $2/3$, and failing to locate the true maximum.

*Mitigation (Deflation):* The standard remedy for a root of known multiplicity $m$ is modified Newton iteration: $x_{n+1} = x_n - m \cdot g(x_n)/g'(x_n)$. Equivalently, one can deflate the iteration by factoring out $(x - x_0)^m$. For $m = 3$, writing $g(x) = (x - x_0)^3 h(x)$ and applying Newton's method to $h(x)$ yields the deflated step:

$$\Delta x = \frac{(x - x_0) \, g(x)}{(x - x_0) \, g'(x) - 3 \, g(x)}$$

The factor of 3 in the denominator corresponds directly to the multiplicity of the spurious root.

**2. Asymptotic vanishing gradients.** As $|x| \to \infty$, the Sigmoid function and its derivatives decay to zero. If the initial guess $x_{\text{guess}}$ falls in an asymptotic region, the local derivative $g'(x) \approx 0$. This results in unbounded step sizes ($\Delta x \to \infty$), causing floating-point overflow (`NaN`).

### 3.2 Bounded Bisection Method (Recommended Architecture)

To guarantee convergence without the risk of vanishing gradient divergence, an unrolled Bisection method is the optimal approach for SIMT execution environments.

By bounding the search space strictly to $[x_0, b]$ (for the right-side extremum) and $[a, x_0]$ (for the left-side extremum), the algorithm iteratively evaluates the midpoint $x_{\text{mid}} = (x_L + x_R)/2$. The sub-interval is selected based on the sign of $g(x_{\text{mid}})$.

**Iteration count analysis.** Bisection is deterministic: each iteration halves the bracket. After $N$ iterations, the uncertainty in the location of the extremum is exactly:

$$\delta_N = \frac{W}{2^N}$$

where $W$ is the initial bracket width ($W = b - x_0$ for the right-side search, $W = x_0 - a$ for the left). To connect this spatial resolution to the tightness tolerance, suppose the secant ratio $r_k(x)$ has curvature $\kappa$ near its maximum $p^* = \max r_k(x)$. Locally, $r_k(x) \approx p^* - \frac{\kappa}{2}(x - x^*)^2$. Mislocating the peak by $\delta_N$ costs at most $\frac{\kappa}{2}\delta_N^2$ in the function value. For a multiplicative tightness tolerance $\tau$ (requiring $\hat{p} \geq p^*/\tau$), the sufficient precision condition is:

$$\delta_N \leq \sqrt{\frac{(\tau - 1) \, p^*}{\tau \, \kappa}}$$

Substituting yields the minimum iteration count:

$$N \geq \log_2\!\left( W \cdot \sqrt{\frac{\tau \, \kappa}{(\tau - 1) \, p^*}} \right)$$

For typical neural network verification intervals ($W \leq 20$, covering most practical trust regions), $N = 15$ iterations give $\delta_{15} \approx 6 \times 10^{-4}$. Since the sigmoid's secant ratio peaks are broad (small $\kappa$), the quadratic value error $\frac{\kappa}{2}\delta^2$ is negligible, comfortably satisfying a $\tau = 1.2$ tolerance.

For extremely wide intervals ($W \sim 10^4$), 15 iterations yield $\delta \approx 0.3$. However, this is precisely the regime where the sigmoid is essentially flat outside $[-10, 10]$, so $p^*$ itself is vanishingly small and the relative tolerance is easily satisfied despite the coarser spatial resolution.

**Advantages:** Complete immunity to flat asymptotic regions and zero reliance on denominator evaluations, guaranteeing numerical stability across arbitrarily large intervals.

---

## 4. Expansion Center Placement

The choice of expansion center $x_0 \in [a, b]$ significantly affects enclosure tightness, yet is often treated as a fixed decision ($x_0 = (a+b)/2$) in practice. For symmetric intervals this is optimal by symmetry, but for asymmetric intervals — which are common when bounding individual neurons whose pre-activation ranges are not centered at zero — off-center placement can substantially improve the bounds.

The key observation is that the secant ratio $r_k(x)$ depends on $x_0$ both through the Taylor polynomial $P_k(x)$ and through the denominator $(x - x_0)^{k+1}$. Shifting $x_0$ toward the region of higher curvature (i.e., toward $x = 0$ where $|\sigma''|$ is maximal) generally reduces the worst-case remainder, because the Taylor polynomial better captures the nonlinearity where it matters most.

A practical heuristic is to clamp $x_0$ to the intersection of $[a, b]$ with the sigmoid's transition region $[-4, 4]$. When $[a, b]$ lies entirely in an asymptotic tail ($a > 4$ or $b < -4$), the sigmoid is nearly linear and $x_0 = (a+b)/2$ suffices. A full optimization over $x_0$ (minimizing the enclosure width as a function of the center) is possible but typically not justified given the marginal gains relative to the added computational cost.

---

## 5. Critical Implementation Constraints

Regardless of the selected framework, implementing these functions in lower-level libraries (e.g., CUDA, JAX, NumPy) requires handling several inherent numerical artifacts.

### 5.1 Catastrophic Cancellation and the L'Hôpital Limit

When evaluating the secant ratio $r_k(x)$ near the expansion center $x_0$, the terms $\sigma(x)$ and $P_k(x)$ become nearly identical. In finite-precision floating-point arithmetic (IEEE 754), the subtraction $\sigma(x) - P_k(x)$ suffers from catastrophic cancellation, yielding exactly $0.0$. Subsequent division by $(x-x_0)^{k+1}$ causes the ratio to collapse, violating the bounds.

**Resolution:** Implement a dynamic safeguard radius $\epsilon$. If $|x - x_0| < \epsilon$, the expression must be replaced by its analytical limit via L'Hôpital's Rule:

$$\lim_{x \to x_0} \frac{\sigma(x) - P_k(x)}{(x-x_0)^{k+1}} = \frac{\sigma^{(k+1)}(x_0)}{(k+1)!}$$

**Precision dependence:** The radius $\epsilon$ must be heavily coupled to the data type. For 64-bit floats (`float64`), $\epsilon \approx 10^{-6}$ is sufficient. For 32-bit floats (`float32`), precision is lost much earlier, requiring a wider radius $\epsilon \approx 10^{-3}$ to prevent degradation.

### 5.2 Discretization Artifacts in Empirical Verification Oracles

Empirical test suites frequently measure bound tightness using uniform discrete grid evaluations (e.g., evaluating 256 points across an interval). For extremely wide intervals (e.g., $[-10^4, 10^4]$), the uniform step size far exceeds the localized width of the Sigmoid transition region. Consequently, the empirical oracle may bypass the true maximum error, severely underestimating the bounding requirement. If an analytically derived secant bound is flagged as "too loose" by an empirical suite under these conditions, the failure is generally an artifact of the oracle's sampling sparsity, not a mathematical flaw in the enclosure function.

---

## 6. Remarks on Layer Composition

The choice between Method A and Method B has implications beyond a single activation function. In a multi-layer verification pipeline, bounding errors compound across layers: the output enclosure of layer $\ell$ becomes the input interval for layer $\ell + 1$. Loose per-layer bounds (Method A) can compound multiplicatively, causing the final enclosure to become vacuously wide after only a few layers. Method B's tighter per-layer bounds mitigate this compounding at the cost of additional computation per layer.

Whether the per-layer overhead of Method B is justified depends on the network depth and the interval widths at each layer. For shallow networks (2–3 layers) or narrow intervals, Method A is typically sufficient. For deeper networks or verification tasks requiring tight final enclosures, Method B — or a hybrid strategy using Method A for layers with narrow intervals and Method B for layers with wide intervals — is recommended.