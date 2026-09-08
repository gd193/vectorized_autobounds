"""
Shared metadata builders for compose kernels.

Provides:
  - build_grouped_tasks: flattened task graph for degree-reduction compose kernels
  - compute_monomial_metadata: multinomial coefficients and exponents for Group A kernels
"""

from math import factorial


def compute_monomial_metadata(dim, max_degree):
    """Compute monomial metadata for polynomial composition up to given degree.

    For each monomial of degree 0..max_degree in ``dim`` variables, returns
    the total degree, multinomial coefficient, and integer exponents.

    Returns:
        (mono_degrees, mono_mcs, exps_static) where each list is indexed by
        monomial index in the standard ordering.
    """
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

    exps_all = dim_degree_to_exponents_cache.static[(dim, max_degree)][0]
    num_total = len(exps_all)

    mono_degrees = []
    mono_mcs = []
    for i in range(num_total):
        d = int(sum(exps_all[i]))
        mono_degrees.append(d)
        if d == 0:
            mono_mcs.append(1.0)
        else:
            mc = factorial(d)
            for e in exps_all[i]:
                mc //= factorial(int(e))
            mono_mcs.append(float(mc))

    exps_static = [[int(exps_all[i][j]) for j in range(dim)] for i in range(num_total)]

    return mono_degrees, mono_mcs, exps_static


def build_grouped_tasks(
    k_vec_all, inv_idx, mc_all, factored_rules, num_real, num_total, dim, py_cast
):
    """Build grouped task metadata from power helper and reduction caches.

    Args:
        k_vec_all: Exponent vectors from integer_power_helper_cache.
        inv_idx: Product-to-target index mapping from integer_power_helper_cache.
        mc_all: Multinomial coefficients from integer_power_helper_cache.
        factored_rules: Degree reduction rules from degree_reduction_cache.
        num_real: Number of real (lower-degree) coefficients in the result.
        num_total: Total number of coefficients in the result polynomial.
        dim: Spatial dimension.
        py_cast: Type cast (int or float) for metadata values.

    Returns:
        (targets, tr_flat, mcs, k_flat, starts) — flat lists consumed by Warp
        kernels via wp.static indexing.
    """
    active = [i for i, k in enumerate(k_vec_all) if k[0] == 0]
    contribs = {
        c: [i for i, v in enumerate([inv_idx[j] for j in active]) if v == c]
        for c in set(inv_idx[j] for j in active)
    }

    grouped = {}
    for rule in factored_rules:
        target = int(rule[0] - num_real)
        for i in range(len(rule[1])):
            key = (target, tuple(int(x) for x in rule[2][i]))
            if key not in grouped:
                grouped[key] = []
            for k_idx in contribs.get(rule[1][i], []):
                grouped[key].append(
                    {
                        "inner_exponents": k_vec_all[active[k_idx]],
                        "coeff": py_cast(mc_all[active[k_idx]]),
                    }
                )

    targets, tr_flat, mcs, k_flat, starts = [], [], [], [], [0]
    for (t, z_exps), terms in grouped.items():
        if not terms:
            continue
        targets.append(t)
        tr_flat.extend(z_exps)
        for term in terms:
            mcs.append(term["coeff"])
            k_flat.extend(term["inner_exponents"][1:])
        starts.append(len(mcs))

    return targets, tr_flat, mcs, k_flat, starts
