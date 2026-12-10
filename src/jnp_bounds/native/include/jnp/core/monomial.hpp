#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/traits.hpp"

namespace jnp {

JNP_HD consteval int binomial(int n, int k) {
    if (k < 0 || k > n) {
        return 0;
    }
    if (k > n - k) {
        k = n - k;
    }
    i64 value = 1;
    for (int i = 1; i <= k; ++i) {
        value = value * (n - k + i) / i;
        if (value > 0x7fffffff) {
            return -1; // The result cannot be represented by an int.
        }
    }
    return static_cast<int>(value);
}

template <int Dim, int Deg>
    requires(Dim >= 1 && Deg >= 0)
struct MonomialBasis {
    static constexpr int dim = Dim;
    static constexpr int deg = Deg;
    static constexpr int n_total = binomial(Dim + Deg, Deg);
    static_assert(n_total > 0, "Monomial count must fit in an int");
    static constexpr int n_fixed = Deg == 0 ? 0 : binomial(Dim + Deg - 1, Deg - 1);
    static constexpr int n_top = n_total - n_fixed;

    struct ExponentTable {
        int e[n_total][Dim]{};
    };

  private:
    JNP_HD static consteval void append_degree(ExponentTable &table, int (&current)[Dim], int &row,
                                               int axis, int remaining) {
        if (axis == Dim - 1) {
            current[axis] = remaining;
            for (int d = 0; d < Dim; ++d) {
                table.e[row][d] = current[d];
            }
            ++row;
            return;
        }
        for (int p = 0; p <= remaining; ++p) {
            current[axis] = p;
            append_degree(table, current, row, axis + 1, remaining - p);
        }
    }

  public:
    JNP_HD static consteval ExponentTable make_exponents() {
        ExponentTable result{};
        int row = 0;
        int current[Dim]{};
        for (int degree = 0; degree <= Deg; ++degree) {
            append_degree(result, current, row, 0, degree);
        }
        return result;
    }

    static constexpr ExponentTable exponents = make_exponents();
};

template <int Dim> struct QuadraticLayout {
    using Basis = MonomialBasis<Dim, 2>;
    int linear_axis[Dim]{};
    int pair_a[Basis::n_top]{};
    int pair_b[Basis::n_top]{};

    JNP_HD consteval QuadraticLayout() {
        constexpr auto exponents = Basis::make_exponents();
        for (int i = 0; i < Dim; ++i) {
            for (int axis = 0; axis < Dim; ++axis) {
                if (exponents.e[1 + i][axis] != 0) {
                    linear_axis[i] = axis;
                    break;
                }
            }
        }
        for (int i = 0; i < Basis::n_top; ++i) {
            const auto &powers = exponents.e[Basis::n_fixed + i];
            int pair[2]{};
            int next = 0;
            for (int axis = 0; axis < Dim; ++axis) {
                for (int p = 0; p < powers[axis]; ++p) {
                    pair[next++] = axis;
                }
            }
            pair_a[i] = pair[0];
            pair_b[i] = pair[1];
        }
    }
};

template <int Dim, int SrcDeg, int DstDeg>
    requires(Dim >= 1 && SrcDeg >= DstDeg && DstDeg >= 0)
struct ReductionPlan {
    using Source = MonomialBasis<Dim, SrcDeg>;
    using Destination = MonomialBasis<Dim, DstDeg>;
    static constexpr int src_total = Source::n_total;
    static constexpr int dst_fixed = Destination::n_fixed;
    static constexpr int dst_top = Destination::n_top;
    static constexpr int n_rows = src_total - dst_fixed;

    struct Row {
        int target_top;
        int source_idx;
        int residual[Dim]{};
    };

    struct Table {
        Row rows[n_rows > 0 ? n_rows : 1]{};
    };

    JNP_HD static consteval Table make_plan() {
        Table result{};
        constexpr auto source = Source::make_exponents();
        constexpr auto destination = Destination::make_exponents();
        bool assigned[src_total]{};
        int next = 0;
        for (int t = 0; t < dst_top; ++t) {
            const auto &beta = destination.e[dst_fixed + t];
            // The fixed prefix has lower degree than beta and cannot be factored.
            for (int s = dst_fixed; s < src_total; ++s) {
                if (assigned[s]) {
                    continue;
                }
                Row row{t, s, {}};
                bool divides = true;
                for (int d = 0; d < Dim; ++d) {
                    row.residual[d] = source.e[s][d] - beta[d];
                    divides = divides && row.residual[d] >= 0;
                }
                if (divides) {
                    assigned[s] = true;
                    result.rows[next++] = row;
                }
            }
        }
        return result;
    }

    static constexpr Table plan = make_plan();
};

} // namespace jnp
