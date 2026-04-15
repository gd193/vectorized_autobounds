"""
Export and analyze sigmoid remainder ratio critical points.
Produces JSON data files and analysis summary for LLM interpretation.
"""

import numpy as np
import json
from bisection_root_finder import (
    find_global_extremum_root, 
    find_global_minimum_root,
    safe_ratio,
    sigmoid,
    sigmoid_d1,
    sigmoid_d2,
    sigmoid_d3
)


def export_degree_data(degree, x0_range=(-10, 10), w_range=(0.1, 20),
                       n_x0=40, n_w=30):
    """Export complete root data for one degree."""
    x0s = np.linspace(*x0_range, n_x0)
    ws = np.linspace(*w_range, n_w)
    
    data = []
    patterns = {'near_neg_x0': 0, 'near_zero': 0, 'near_x0': 0, 
                'near_boundary': 0, 'other': 0}
    
    max_vals = []
    min_vals = []
    max_roots = []
    min_roots = []
    
    for i, w in enumerate(ws):
        for j, x0 in enumerate(x0s):
            rx_max, rv_max = find_global_extremum_root(x0, w, degree)
            rx_min, rv_min = find_global_minimum_root(x0, w, degree)
            
            max_vals.append(rv_max)
            min_vals.append(rv_min)
            max_roots.append(rx_max)
            min_roots.append(rx_min)
            
            # Classify patterns
            for rx in [rx_max, rx_min]:
                if np.abs(rx - (-x0)) < 0.3:
                    patterns['near_neg_x0'] += 1
                elif np.abs(rx) < 0.3:
                    patterns['near_zero'] += 1
                elif np.abs(rx - x0) < 0.3:
                    patterns['near_x0'] += 1
                elif np.abs(rx - (x0 - w/2)) < 0.3 or np.abs(rx - (x0 + w/2)) < 0.3:
                    patterns['near_boundary'] += 1
                else:
                    patterns['other'] += 1
            
            data.append({
                'x0': float(x0),
                'w': float(w),
                'max_root': float(rx_max),
                'max_val': float(rv_max),
                'min_root': float(rx_min),
                'min_val': float(rv_min),
                'max_norm': float((rx_max - x0) / (w/2)) if w > 0 else 0,
                'min_norm': float((rx_min - x0) / (w/2)) if w > 0 else 0
            })
    
    max_roots = np.array(max_roots)
    min_roots = np.array(min_roots)
    max_vals = np.array(max_vals)
    min_vals = np.array(min_vals)
    
    # Analyze correlation with -x0, 0, x0
    x0s_grid = np.repeat(x0s, n_w)
    
    results = {
        'degree': degree,
        'config': {
            'x0_range': list(x0_range),
            'w_range': list(w_range),
            'n_x0': n_x0,
            'n_w': n_w
        },
        'summary': {
            'patterns': patterns,
            'dominant_pattern': max(patterns, key=patterns.get),
            'total_samples': len(data)
        },
        'statistics': {
            'max_root': {
                'min': float(np.min(max_roots)),
                'max': float(np.max(max_roots)),
                'mean': float(np.mean(max_roots)),
                'std': float(np.std(max_roots)),
                'corr_with_neg_x0': float(np.corrcoef(max_roots, -x0s_grid)[0,1]),
                'corr_with_zero': float(np.corrcoef(max_roots, np.zeros_like(max_roots))[0,1]),
                'corr_with_x0': float(np.corrcoef(max_roots, x0s_grid)[0,1])
            },
            'min_root': {
                'min': float(np.min(min_roots)),
                'max': float(np.max(min_roots)),
                'mean': float(np.mean(min_roots)),
                'std': float(np.std(min_roots)),
                'corr_with_neg_x0': float(np.corrcoef(min_roots, -x0s_grid)[0,1]),
                'corr_with_zero': float(np.corrcoef(min_roots, np.zeros_like(min_roots))[0,1]),
                'corr_with_x0': float(np.corrcoef(min_roots, x0s_grid)[0,1])
            },
            'max_val': {
                'min': float(np.min(max_vals)),
                'max': float(np.max(max_vals)),
                'mean': float(np.mean(max_vals)),
                'std': float(np.std(max_vals))
            },
            'min_val': {
                'min': float(np.min(min_vals)),
                'max': float(np.max(min_vals)),
                'mean': float(np.mean(min_vals)),
                'std': float(np.std(min_vals))
            }
        },
        'formula_analysis': analyze_formulas(degree, max_roots, min_roots, x0s_grid, ws),
        'data': data
    }
    
    return results


def analyze_formulas(degree, max_roots, min_roots, x0s, ws):
    """Try to fit simple formulas to root locations."""
    analysis = []
    
    # Test formulas: x* = -x0, x* = 0, x* = x0, x* = -x0/2
    formulas = [
        ('x_star = -x0', lambda x0: -x0),
        ('x_star = 0', lambda x0: np.zeros_like(x0)),
        ('x_star = x0', lambda x0: x0),
        ('x_star = -x0/2', lambda x0: -x0/2),
        ('x_star = x0/2', lambda x0: x0/2),
    ]
    
    for name, formula in formulas:
        # Max roots
        err_max = np.mean(np.abs(max_roots - formula(x0s)))
        # Min roots  
        err_min = np.mean(np.abs(min_roots - formula(x0s)))
        
        analysis.append({
            'formula': name,
            'error_max_roots': float(err_max),
            'error_min_roots': float(err_min),
            'error_combined': float((err_max + err_min) / 2)
        })
    
    # Sort by combined error
    analysis.sort(key=lambda x: x['error_combined'])
    
    return {
        'tested_formulas': analysis,
        'best_for_max': analysis[0]['formula'] if analysis else None,
        'recommendation': generate_recommendation(degree, analysis)
    }


def generate_recommendation(degree, formula_analysis):
    """Generate enclosure recommendation based on formula analysis."""
    best = formula_analysis[0]
    
    if best['error_combined'] < 0.5:
        return f"Use fixed evaluation point: {best['formula']}"
    elif best['error_combined'] < 2.0:
        return f"Approximate with {best['formula']} but verify bounds"
    else:
        return "No simple formula - use Lagrange remainder or numerical optimization"


def main():
    print("=" * 60)
    print("Sigmoid Remainder Ratio Critical Point Analysis")
    print("=" * 60)
    
    all_results = {}
    
    for deg in [1, 2, 3]:
        print(f"\n{'='*60}")
        print(f"DEGREE {deg}")
        print(f"{'='*60}")
        
        results = export_degree_data(deg, n_x0=40, n_w=30)
        
        # Save individual file
        fname = f'root_analysis_deg{deg}.json'
        with open(fname, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved: {fname}")
        
        # Print summary
        print(f"\nPattern distribution:")
        for k, v in results['summary']['patterns'].items():
            pct = 100 * v / results['summary']['total_samples']
            print(f"  {k}: {v} ({pct:.1f}%)")
        
        print(f"\nDominant pattern: {results['summary']['dominant_pattern']}")
        
        print(f"\nFormula analysis:")
        for i, fa in enumerate(results['formula_analysis']['tested_formulas'][:3]):
            print(f"  {i+1}. {fa['formula']}: error={fa['error_combined']:.3f}")
        
        print(f"\nRecommendation: {results['formula_analysis']['recommendation']}")
        
        all_results[f'degree_{deg}'] = {
            'summary': results['summary'],
            'statistics': results['statistics'],
            'formula_analysis': results['formula_analysis'],
            'recommendation': results['formula_analysis']['recommendation']
        }
    
    # Save summary
    with open('root_analysis_summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n{'='*60}")
    print(f"Summary saved: root_analysis_summary.json")
    print(f"{'='*60}")
    
    # Generate final recommendations
    print("\n" + "="*60)
    print("FINAL RECOMMENDATIONS FOR SIGMOID ENCLOSURE")
    print("="*60)
    for deg in [1, 2, 3]:
        rec = all_results[f'degree_{deg}']['recommendation']
        print(f"Degree {deg}: {rec}")


if __name__ == '__main__':
    main()
