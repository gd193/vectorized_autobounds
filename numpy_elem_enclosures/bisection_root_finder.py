"""
Bisection root finder for sigmoid remainder ratio critical points.

Finds roots of r_k'(x) = 0 where r_k(x) = [sigma(x) - P_k(x)] / (x - x0)^k
as a function of interval center x0 and width w.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import json

# --- Sigmoid and derivatives ---
def sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

def sigmoid_d1(x):
    s = sigmoid(x)
    return s * (1.0 - s)

def sigmoid_d2(x):
    s = sigmoid(x)
    return s * (1.0 - s) * (1.0 - 2.0 * s)

def sigmoid_d3(x):
    s = sigmoid(x)
    s1 = s * (1.0 - s)
    s2 = s1 * (1.0 - 2.0 * s)
    return s2 * (1.0 - 2.0 * s) - 2.0 * s1 * s1


def safe_ratio(x, x0, degree):
    """Compute remainder ratio r_k(x) with L'Hopital near x0."""
    dx = x - x0
    p0 = sigmoid(x0)
    p1 = sigmoid_d1(x0)
    p2 = sigmoid_d2(x0) * 0.5

    if degree == 1:
        num = sigmoid(x) - p0
        denom = dx
        limit = p1
    elif degree == 2:
        num = sigmoid(x) - (p0 + p1 * dx)
        denom = dx ** 2
        limit = sigmoid_d2(x0) * 0.5
    elif degree == 3:
        num = sigmoid(x) - (p0 + p1 * dx + p2 * dx ** 2)
        denom = dx ** 3
        limit = sigmoid_d3(x0) / 6.0

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = num / denom
    return np.where(np.abs(dx) < 1e-10, limit, ratio)


def ratio_derivative(x, x0, degree, eps=1e-8):
    """Numerical derivative of r_k(x) w.r.t. x via central differences."""
    return (safe_ratio(x + eps, x0, degree) - safe_ratio(x - eps, x0, degree)) / (2 * eps)


def bisection(f, a, b, tol=1e-12, max_iter=100):
    """
    Standard bisection root finder for f on [a, b].
    Returns root or None if no sign change.
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        return None
    for _ in range(max_iter):
        mid = (a + b) / 2.0
        fm = f(mid)
        if abs(fm) < tol or (b - a) < tol:
            return mid
        if fa * fm < 0:
            b = mid
        else:
            a = mid
            fa = fm
    return (a + b) / 2.0


def find_all_roots(x0_val, w_val, degree, n_scan=2000):
    """
    Find all critical points of r_k(x) in [x0 - w/2, x0 + w/2]
    by scanning for sign changes in r_k'(x), then bisecting.
    """
    a = x0_val - w_val / 2.0
    b = x0_val + w_val / 2.0

    # Scan for sign changes
    xs = np.linspace(a, b, n_scan)
    # Exclude a small neighborhood around x0 where the ratio has a removable singularity
    mask = np.abs(xs - x0_val) > 1e-6
    xs = xs[mask]
    if len(xs) < 2:
        return []

    derivs = ratio_derivative(xs, x0_val, degree)
    roots = []
    for i in range(len(xs) - 1):
        if derivs[i] * derivs[i + 1] < 0:
            root = bisection(
                lambda x: ratio_derivative(x, x0_val, degree),
                xs[i], xs[i + 1]
            )
            if root is not None:
                roots.append(root)
    return roots


def find_global_extremum_root(x0_val, w_val, degree, n_scan=2000):
    """
    Find the critical point where r_k achieves its global maximum
    over [x0 - w/2, x0 + w/2]. Returns (root_x, r_k(root_x)).
    """
    roots = find_all_roots(x0_val, w_val, degree, n_scan)
    a = x0_val - w_val / 2.0
    b = x0_val + w_val / 2.0

    # Evaluate ratio at all critical points + endpoints
    candidates = [a, b] + roots
    best_x = a
    best_val = -np.inf
    for c in candidates:
        val = safe_ratio(c, x0_val, degree)
        if val > best_val:
            best_val = val
            best_x = c
    return best_x, best_val


def find_global_minimum_root(x0_val, w_val, degree, n_scan=2000):
    """
    Find the critical point where r_k achieves its global minimum
    over [x0 - w/2, x0 + w/2]. Returns (root_x, r_k(root_x)).
    """
    roots = find_all_roots(x0_val, w_val, degree, n_scan)
    a = x0_val - w_val / 2.0
    b = x0_val + w_val / 2.0

    candidates = [a, b] + roots
    best_x = a
    best_val = np.inf
    for c in candidates:
        val = safe_ratio(c, x0_val, degree)
        if val < best_val:
            best_val = val
            best_x = c
    return best_x, best_val


# =====================================================
# JSON Export: numerical data for LLM analysis
# =====================================================

def export_root_data_json(degree, x0_range=(-10, 10), w_range=(0.1, 20),
                          n_x0=80, n_w=60, output_file=None):
    """
    Export root location and value data as JSON for LLM analysis.
    
    Returns dict with:
      - x0s: list of x0 centers
      - ws: list of widths
      - data: 2D array [w_idx, x0_idx] with {root_x, root_val, normalized_root}
      - summary: statistics about root patterns
    """
    x0s = np.linspace(*x0_range, n_x0)
    ws = np.linspace(*w_range, n_w)

    data_grid = []
    root_patterns = {'near_neg_x0': 0, 'near_zero': 0, 'near_x0': 0, 'other': 0}

    for i, w in enumerate(ws):
        row = []
        for j, x0 in enumerate(x0s):
            rx_max, rv_max = find_global_extremum_root(x0, w, degree)
            rx_min, rv_min = find_global_minimum_root(x0, w, degree)
            
            # Normalize root location relative to x0
            norm_root_max = (rx_max - x0) / (w / 2) if w > 0 else 0
            norm_root_min = (rx_min - x0) / (w / 2) if w > 0 else 0
            
            # Classify pattern
            for rx in [rx_max, rx_min]:
                if np.abs(rx - (-x0)) < 0.5:
                    root_patterns['near_neg_x0'] += 1
                elif np.abs(rx) < 0.5:
                    root_patterns['near_zero'] += 1
                elif np.abs(rx - x0) < 0.5:
                    root_patterns['near_x0'] += 1
                else:
                    root_patterns['other'] += 1
            
            row.append({
                'x0': float(x0),
                'w': float(w),
                'max_root_x': float(rx_max),
                'max_root_val': float(rv_max),
                'min_root_x': float(rx_min),
                'min_root_val': float(rv_min),
                'norm_root_max': float(norm_root_max),
                'norm_root_min': float(norm_root_min)
            })
        data_grid.append(row)

    result = {
        'degree': degree,
        'x0_range': list(x0_range),
        'w_range': list(w_range),
        'n_x0': n_x0,
        'n_w': n_w,
        'x0s': [float(x) for x in x0s],
        'ws': [float(w) for w in ws],
        'data': data_grid,
        'summary': {
            'root_patterns': root_patterns,
            'total_points': n_x0 * n_w * 2,
            'pattern_dominant': max(root_patterns, key=root_patterns.get)
        }
    }

    if output_file is None:
        output_file = f'root_data_deg{degree}.json'
    
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Exported: {output_file}")
    print(f"  Pattern distribution: {root_patterns}")
    return result


def generate_summary_report(degrees=[1, 2, 3], output_file='root_analysis_summary.json'):
    """
    Generate a summary report analyzing root patterns across all degrees.
    """
    report = {
        'analysis': 'Sigmoid remainder ratio critical points',
        'degrees': {}
    }

    for deg in degrees:
        print(f"Analyzing degree {deg}...")
        data = export_root_data_json(deg)
        
        # Compute statistics
        all_max_roots = []
        all_min_roots = []
        for row in data['data']:
            for pt in row:
                all_max_roots.append(pt['max_root_x'])
                all_min_roots.append(pt['min_root_x'])

        report['degrees'][str(deg)] = {
            'pattern_distribution': data['summary']['root_patterns'],
            'dominant_pattern': data['summary']['pattern_dominant'],
            'max_root_stats': {
                'min': float(np.min(all_max_roots)),
                'max': float(np.max(all_max_roots)),
                'mean': float(np.mean(all_max_roots)),
                'std': float(np.std(all_max_roots))
            },
            'min_root_stats': {
                'min': float(np.min(all_min_roots)),
                'max': float(np.max(all_min_roots)),
                'mean': float(np.mean(all_min_roots)),
                'std': float(np.std(all_min_roots))
            },
            'formula_hypothesis': hypothesize_formula(deg, all_max_roots, all_min_roots, data['x0s'])
        }

    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nSummary report: {output_file}")
    return report


def hypothesize_formula(degree, max_roots, min_roots, x0s):
    """
    Analyze root patterns to hypothesize closed-form formulas.
    """
    # Check if roots cluster around -x0, 0, or x0
    hypotheses = []
    
    # Test max roots against -x0 pattern
    neg_x0_errors = []
    zero_errors = []
    x0_errors = []
    
    for i, x0 in enumerate(x0s):
        for row in [max_roots, min_roots]:
            if len(row) > i:
                neg_x0_errors.append(abs(row[i] - (-x0)))
                zero_errors.append(abs(row[i] - 0))
                x0_errors.append(abs(row[i] - x0))
    
    avg_neg_x0 = np.mean(neg_x0_errors) if neg_x0_errors else float('inf')
    avg_zero = np.mean(zero_errors) if zero_errors else float('inf')
    avg_x0 = np.mean(x0_errors) if x0_errors else float('inf')
    
    best_fit = min([('x* = -x0', avg_neg_x0), ('x* = 0', avg_zero), ('x* = x0', avg_x0)], 
                   key=lambda x: x[1])
    
    hypotheses.append({
        'best_fit': best_fit[0],
        'avg_error': float(best_fit[1]),
        'confidence': 'high' if best_fit[1] < 1.0 else 'medium' if best_fit[1] < 3.0 else 'low'
    })
    
    return hypotheses


# =====================================================
# Plotting: root location as a function of x0 and w
# =====================================================

def plot_root_location_vs_x0_w(degree, x0_range=(-10, 10), w_range=(0.1, 20),
                                 n_x0=80, n_w=60, extremum='max'):
    """
    2D heatmap of the critical point location (where r_k achieves its
    global max or min) as a function of x0 and width w.
    """
    x0s = np.linspace(*x0_range, n_x0)
    ws = np.linspace(*w_range, n_w)

    root_locs = np.full((n_w, n_x0), np.nan)
    root_vals = np.full((n_w, n_x0), np.nan)

    find_fn = find_global_extremum_root if extremum == 'max' else find_global_minimum_root

    for i, w in enumerate(ws):
        for j, x0 in enumerate(x0s):
            rx, rv = find_fn(x0, w, degree)
            root_locs[i, j] = rx
            root_vals[i, j] = rv
        if (i + 1) % 10 == 0:
            print(f"  w row {i+1}/{n_w} done")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Root location
    im1 = axes[0].imshow(root_locs, aspect='auto', origin='lower',
                          extent=[x0_range[0], x0_range[1], w_range[0], w_range[1]],
                          cmap='RdBu_r')
    axes[0].set_xlabel('x0')
    axes[0].set_ylabel('width w')
    axes[0].set_title(f'Degree {degree}: Location of r_{degree} {extremum}imum')
    plt.colorbar(im1, ax=axes[0], label='x* (root location)')

    # Plot 2: Root value (the ratio value at the extremum)
    im2 = axes[1].imshow(root_vals, aspect='auto', origin='lower',
                          extent=[x0_range[0], x0_range[1], w_range[0], w_range[1]],
                          cmap='viridis')
    axes[1].set_xlabel('x0')
    axes[1].set_ylabel('width w')
    axes[1].set_title(f'Degree {degree}: Value of r_{degree} at {extremum}imum')
    plt.colorbar(im2, ax=axes[1], label=f'r_{degree}(x*)')

    plt.tight_layout()
    plt.savefig(f'root_location_deg{degree}_{extremum}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: root_location_deg{degree}_{extremum}.png")


def plot_root_location_1d(degree, w_fixed=10.0, x0_range=(-10, 10), n_x0=200):
    """
    1D plot: root location vs x0 for a fixed width.
    """
    x0s = np.linspace(*x0_range, n_x0)
    max_locs = np.zeros(n_x0)
    min_locs = np.zeros(n_x0)
    max_vals = np.zeros(n_x0)
    min_vals = np.zeros(n_x0)

    for j, x0 in enumerate(x0s):
        rx, rv = find_global_extremum_root(x0, w_fixed, degree)
        max_locs[j] = rx
        max_vals[j] = rv
        rx2, rv2 = find_global_minimum_root(x0, w_fixed, degree)
        min_locs[j] = rx2
        min_vals[j] = rv2

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    axes[0].plot(x0s, max_locs, 'r-', lw=1.5, label='max location')
    axes[0].plot(x0s, min_locs, 'b-', lw=1.5, label='min location')
    axes[0].plot(x0s, x0s, 'k--', lw=0.5, alpha=0.5, label='x = x0')
    axes[0].plot(x0s, -x0s, 'g--', lw=0.5, alpha=0.5, label='x = -x0')
    axes[0].set_xlabel('x0')
    axes[0].set_ylabel('x* (root location)')
    axes[0].set_title(f'Degree {degree}: Critical point location vs x0 (width={w_fixed})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x0s, max_vals, 'r-', lw=1.5, label='max value')
    axes[1].plot(x0s, min_vals, 'b-', lw=1.5, label='min value')
    axes[1].set_xlabel('x0')
    axes[1].set_ylabel('r_k(x*)')
    axes[1].set_title(f'Degree {degree}: Ratio value at critical point vs x0 (width={w_fixed})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'root_location_1d_deg{degree}_w{w_fixed}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: root_location_1d_deg{degree}_w{w_fixed}.png")


if __name__ == '__main__':
    import sys
    
    # Export JSON data first (LLM-interpretable)
    print("=== Exporting JSON data (quick mode) ===")
    for deg in [1, 2, 3]:
        print(f"\nDegree {deg}:")
        export_root_data_json(deg, n_x0=30, n_w=20, output_file=f'root_data_deg{deg}_quick.json')
    
    print("\nJSON export complete.")
    if len(sys.argv) > 1 and sys.argv[1] == '--json-only':
        pass
    elif len(sys.argv) > 1:
        # Generate plots (human-interpretable)
        for deg in [1, 2, 3]:
            print(f"\n=== Degree {deg} ===")
            print("1D plots (fixed width)...")
            plot_root_location_1d(deg, w_fixed=10.0)
            plot_root_location_1d(deg, w_fixed=100.0)

            print("2D heatmaps...")
            plot_root_location_vs_x0_w(deg, extremum='max', n_x0=60, n_w=40)
            plot_root_location_vs_x0_w(deg, extremum='min', n_x0=60, n_w=40)
