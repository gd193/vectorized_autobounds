#pragma once

#include "jnp/composition/centered.hpp"
#include "jnp/composition/concepts.hpp"
#include "jnp/composition/parts.hpp"
#include "jnp/composition/generic.hpp"
#include "jnp/composition/path.hpp"
#include "jnp/composition/sharp.hpp"

namespace jnp {

template <class Prim, class Algo, Scalar T, int Dim, int Deg, Form F>
JNP_HD JNP_FORCEINLINE ComposeResult<T, Dim, Deg> compose(const Enclosure<T, Dim, Deg, F> &P,
                                                          const Box<T, Dim> &X, Interval<T> Y) {
    return Algo::template compose<Prim>(P, X, Y);
}

} // namespace jnp
