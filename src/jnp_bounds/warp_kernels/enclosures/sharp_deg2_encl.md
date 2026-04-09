Here is the complete summary of **Theorem 2** from the `AutoBound` paper, exactly how to implement its mathematically perfect $O(1)$ bounds, and the strict list of functions it applies to.

### 1. The Core Theorem (Summary)
Theorem 2 solves the problem of finding the absolute tightest possible interval $[I_{\text{lower}}, I_{\text{upper}}]$ for a quadratic (Degree 2) Taylor polynomial enclosure over a trust region $[a, b]$. 

To find this interval, one must find the absolute minimum and maximum of the Taylor remainder ratio:
$$r_2(x) \triangleq \frac{f(x) - \big(f(x_0) + f'(x_0)(x-x_0)\big)}{(x-x_0)^2}$$

Normally, finding the maximum of this complex non-linear ratio requires an expensive iterative search. However, Theorem 2 proves a mathematical "magic trick": **If the function's second derivative (Hessian) has specific symmetry, the maximum error is permanently anchored exactly at $x = -x_0$.** Because the ratio strictly increases before $-x_0$ and strictly decreases after $-x_0$, the algorithm never has to search. The maximum must be at $-x_0$, and the minimum must be at one of the farthest edges of the trust region ($a$ or $b$).

---

### 2. Valid Functions
To use this bypass, the function $f(x)$ must satisfy **two strict conditions**:
1.  **Even-Symmetric Hessian:** The second derivative must be perfectly symmetric across the y-axis: $f''(x) = f''(-x)$.
2.  **Monotonically Decreasing:** The second derivative must strictly decrease as it moves away from the origin ($x \ge 0$). 

Because of these rules, this sharp degree 2 implementation is strictly valid for the following neural network activation functions:
* **GELU** * **Swish (SiLU)** and **Hard SiLU**
* **Softplus**

*Note: It is NOT valid for functions like $e^x$, $\log(x)$, or absolute value, because their second derivatives are not even-symmetric.*

---

### 3. How to Implement the Sharp Degree 2 Bound
Implementing this is incredibly fast because it only requires evaluating the ratio at exactly three points. Here is the generalized, mathematically stable algorithm:

**Step 1: Define the safe remainder ratio function.**
Because dividing by $(x-x_0)^2$ causes catastrophic floating-point cancellation when $x$ is very close to $x_0$, you must use L'Hôpital's rule to safely evaluate the singularity. The mathematical limit as $x \to x_0$ is exactly $\frac{1}{2}f''(x_0)$.

**Step 2: Constrain the theoretical root.**
The theorem states the maximum is at $-x_0$. However, if $-x_0$ falls completely outside your user-defined trust region $[a, b]$, you must clamp it to the nearest boundary.
$$c = \min\big(b, \max(a, -x_0)\big)$$

**Step 3: Evaluate and assign bounds.**
* The **upper bound** is always the ratio evaluated at the clamped symmetry point $c$.
* The **lower bound** is always the minimum of the ratio evaluated at the two boundaries $a$ and $b$.

Here is the clean JAX implementation of this exact logic:

```python
import jax
import jax.numpy as jnp

def get_sharp_k2_enclosure(f, x0, a, b):
    """
    Computes the Sharp Degree 2 Taylor Enclosure for valid symmetric functions.
    """
    # 1. Autodiff the derivatives
    f_1 = jax.grad(f)
    f_2 = jax.grad(f_1)

    # 2. Define the numerically stable ratio function
    def safe_ratio(x):
        dx = x - x0
        P_1 = f(x0) + f_1(x0) * dx
        ratio = (f(x) - P_1) / (dx**2)
        
        # Fallback for the 0/0 singularity at x = x0
        limit_val = f_2(x0) / 2.0
        return jnp.where(jnp.abs(dx) < 1e-7, limit_val, ratio)

    # 3. Theorem 2 Logic: Clamp the symmetry anchor point to the trust region
    c = jnp.minimum(b, jnp.maximum(-x0, a))
    
    # 4. Compute optimal intervals in O(1) time
    I_upper = safe_ratio(c)
    I_lower = jnp.minimum(safe_ratio(a), safe_ratio(b))
    
    # Return the exact enclosure coefficients
    return f(x0), f_1(x0), I_lower, I_upper
```