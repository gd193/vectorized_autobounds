#pragma once

#include "jnp/core/enclosure.hpp"

namespace jnp::concepts {

template <class P, int Deg>
concept Primitive =
    Scalar<typename P::Scalar> && requires(typename P::Scalar c, Interval<typename P::Scalar> dom) {
        { P::template native_jet<Deg>(c) } -> same_as<Jet<typename P::Scalar, Deg>>;
        { P::template top_coeff<Deg>(c, dom) } -> same_as<Interval<typename P::Scalar>>;
    };

template <class P>
concept HasImage = requires(Interval<typename P::Scalar> dom) {
    { P::image(dom) } -> same_as<Interval<typename P::Scalar>>;
};

template <class P>
concept PathPrimitive =
    Primitive<P, 2> && requires(Interval<typename P::Scalar> v, Interval<typename P::Scalar> u) {
        { P::path_slope(v, u) } -> same_as<Interval<typename P::Scalar>>;
    };

template <class P>
concept MonotonePathPrimitive =
    Primitive<P, 2> && Primitive<P, 1> &&
    requires(typename P::Scalar c, typename P::Scalar x, Interval<typename P::Scalar> v,
             Interval<typename P::Scalar> u, bool (*accept_bool)(bool)) {
        { P::template ratio<1>(c, x) } -> same_as<Interval<typename P::Scalar>>;
        accept_bool(P::is_monotone_increasing);
        { P::path_domain_valid(v, u) } -> same_as<bool>;
    };

template <class P, int Dim>
concept ConvexPathPrimitive =
    PathPrimitive<P> && requires(const Prepared<typename P::Scalar, Dim, 2> &p,
                                 Interval<typename P::Scalar> curve, typename P::Scalar slope) {
        {
            P::template convex_candidate<Dim>(p, curve, slope)
        } -> same_as<Vec<Interval<typename P::Scalar>, MonomialBasis<Dim, 2>::n_top>>;
    };

template <class P>
concept SharpScalarPrimitive =
    Primitive<P, 2> && requires(const Prepared<typename P::Scalar, 1, 2> &p) {
        { P::sharp_quadratic(p) } -> same_as<Interval<typename P::Scalar>>;
    };

} // namespace jnp::concepts
