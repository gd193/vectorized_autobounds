"""Register-local sin and cos, with CUDA's native binary32 rounding sequence."""

import warp as wp


@wp.func_native("""
#ifdef __CUDA_ARCH__
    float r;
    int quadrant;
    if (small_angle || fabsf(x) < 105615.0f) {
        // Cody-Waite reduction with the three split pi/2 terms used by libdevice.
        quadrant = __float2int_rn(x * 0x1.45f306p-1f);
        float q = quadrant;
        r = fmaf(q, -0x1.921fb4p+0f, x);
        r = fmaf(q, -0x1.4442d0p-24f, r);
        r = fmaf(q, -0x1.84698ap-48f, r);
    } else if (isfinite(x)) {
        // Payne-Hanek: multiply the significand by the first 192 bits of 2/pi.
        // Keep only the three adjacent limbs needed at this exponent.
        unsigned bits = __float_as_uint(x);
        unsigned mantissa = (bits << 8) | 0x80000000u;
        int exponent = static_cast<int>((bits >> 23) & 255) - 128;
        int index = 4 - (exponent >> 5);
        const unsigned two_over_pi[] = {
            0x3c439041, 0xdb629599, 0xf534ddc0, 0xfc2757d1,
            0x4e441529, 0xa2f9836e, 0
        };
        using U64 = unsigned long long;
        U64 carry = 0;
        unsigned a = 0, b = 0, c = 0;
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            U64 product = U64(mantissa) * two_over_pi[i] + carry;
            if (i == index) a = unsigned(product);
            if (i == index + 1) b = unsigned(product);
            if (i == index + 2) c = unsigned(product);
            carry = product >> 32;
        }
        unsigned hi = __funnelshift_l(b, c, exponent & 31);
        unsigned lo = __funnelshift_l(a, b, exponent & 31);
        unsigned round_up = (hi >> 29) & 1;
        quadrant = static_cast<int>((hi >> 30) + round_up);
        U64 fraction = ((U64(hi) << 32) | lo) << 2;
        if (round_up) fraction = ~fraction;

        // Native reduction rounds the fractional turn to 53 bits, multiplies
        // by the native pi/2 constant at 53 bits and then rounds to float.
        // Retain both ties-to-even decisions using integer significands.
        r = 0.0f;
        if (fraction) {
            int leading = __clzll(fraction);
            U64 normalized = fraction << leading;
            U64 significand = normalized >> 11;
            unsigned tail = unsigned(normalized) & 2047;
            significand += tail > 1024 || (tail == 1024 && (significand & 1));
            const U64 pi_over_two = 0x1921fb54442d19ull;
            U64 high = __umul64hi(significand, pi_over_two);
            U64 low = significand * pi_over_two;
            int shift = high >= (1ull << 41) ? 53 : 52;
            U64 rounded = (high << (64 - shift)) | (low >> shift);
            U64 half = 1ull << (shift - 1);
            U64 remainder = low & (2 * half - 1);
            rounded += remainder > half || (remainder == half && (rounded & 1));
            r = __ull2float_rn(rounded) * __int_as_float((shift + 22 - leading) << 23);
        }
        if (bits >> 31) quadrant = -quadrant;
        if ((bits >> 31) != round_up) r = -r;
    } else {
        r = x * 0.0f;
        quadrant = 0;
    }

    // Libdevice sinf/cosf minimax polynomials on the reduced quadrant.
    float z = r * r;
    float s = fmaf(-0x1.9a82a6p-13f, z, 0x1.110bc8p-7f);
    s = fmaf(s, z, -0x1.555550p-3f);
    s = fmaf(s, __fmaf_rn(z, r, 0.0f), r);
    float c = fmaf(0x1.975800p-16f, z, -0x1.6c0fdap-10f);
    c = fmaf(c, z, 0x1.555576p-5f);
    c = fmaf(c, z, -0x1.fffffep-2f);
    c = fmaf(c, z, 1.0f);
    float sine = quadrant & 1 ? c : s;
    float cosine = quadrant & 1 ? s : c;
    return wp::vec2f(quadrant & 2 ? -sine : sine, (quadrant + 1) & 2 ? -cosine : cosine);
#else
    return wp::vec2f(__builtin_sinf(x), __builtin_cosf(x));
#endif
""")
def _sincos(x: wp.float32, small_angle: bool) -> wp.vec2f: ...


@wp.func
def sincos(x: wp.float32) -> wp.vec2f:
    return _sincos(x, False)


@wp.func
def sincos(x: wp.float64) -> wp.vec2d:
    return wp.vec2d(wp.sin(x), wp.cos(x))


@wp.func
def cos_small(x: wp.float32) -> wp.float32:
    """Cosine for |x| < 105615, including all cubic root angles."""
    return _sincos(x, True)[1]


@wp.func
def cos_small(x: wp.float64) -> wp.float64:
    return wp.cos(x)
