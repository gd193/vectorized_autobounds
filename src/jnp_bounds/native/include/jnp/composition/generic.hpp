#pragma once

#include "jnp/algebra/arithmetic.hpp"
#include "jnp/composition/parts.hpp"

namespace jnp::algo {

struct Generic {
    template <class Prim, Scalar T, int Dim, int Deg, Form F>
        requires concepts::Primitive<Prim, Deg> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, Deg>
    compose(const Enclosure<T, Dim, Deg, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto p = comp::prepare_parts(P, X, Y);
        const auto jet = Prim::template native_jet<Deg>(p.r[0]);
        const auto curve = Prim::template top_coeff<Deg>(p.r[0], p.U);
        Enclosure<T, Dim, Deg> out{comp::assemble_fixed<T, Dim>(p.r, jet), {}};

        auto delta = P;
        delta.fixed[0] = T(0);
        Enclosure<T, Dim, Deg> power = delta;
        const auto accumulate = [&]<usize K>() {
            auto factor = curve;
            if constexpr (K < Deg - 1) {
                factor = Interval<T>::point(jet.coeffs[K + 1]);
            }
            [&]<usize... I>(index_sequence<I...>) {
                ((out.top[I] = interval::add(out.top[I], interval::mul(factor, power.top[I]))),
                 ...);
            }(make_index_sequence<MonomialBasis<Dim, Deg>::n_top>{});
            if constexpr (K == 0 && Deg > 1) {
                power = algebra::reduced_product(delta, delta, X);
            } else if constexpr (K < Deg - 1) {
                power = algebra::reduced_product(power, delta, X);
            }
        };
        [&]<usize... K>(index_sequence<K...>) {
            (accumulate.template operator()<K>(), ...);
        }(make_index_sequence<Deg>{});
        return {out, comp::output_range<Prim>(out, X, p.U)};
    }
};

} // namespace jnp::algo
