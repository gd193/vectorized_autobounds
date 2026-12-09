  struct State {
    T c, s, a;
    T sigmoid, sigmoid_derivative, tail_slope, base, tail_value;
  };
  static WP_FORCEINLINE T root_sqrt(T x) { return sqrtf(x); }
  static WP_FORCEINLINE bool near_center(State, T d) { return fabsf(d) <= 2; }
  static WP_FORCEINLINE T gate(T x) {
    T e = expf(-fabsf(x));
    return divide(x < 0 ? e : T(1), 1 + e);
  }
  // Subtract the affine asymptote at the center before forming residuals.
  static WP_FORCEINLINE T tailgate(T x, T base) { return base ? -gate(-x) : gate(x); }
  static WP_FORCEINLINE State state(T c, T s) {
    T e = expf(-fabsf(c)), den = 1 + e, d = divide(e, den * den);
    T base = c > 0, tail = divide(e, den), z = base ? -tail : tail;
    T slope = fmaf(c, d, z);
    if (fabsf(c + T(1.2784645427610737)) < T(.125)) {
      constexpr T m = T(-1.2784645427610737);
      constexpr T ml = T(1.2979282650203141e-8);
      T dx = (c - m) - ml;
      slope = d * fmaf(T(.2784645427610738), expm1f(dx), dx);
    }
    return {c, s, T(0), c < 0 ? tail : divide(1, den), d, slope, base, c * z};
  }
  // Even series for (coth(d/2)/2 - 1/d)/d on |d| <= 2.
  static WP_FORCEINLINE T coth_series(T d) {
    T z = d * d, c = 0;
    c = fmaf(z, c, -2.174868698558e-16f);
    c = fmaf(z, c, 8.586062056278e-15f);
    c = fmaf(z, c, -3.389680296323e-13f);
    c = fmaf(z, c, 1.338253653068e-11f);
    c = fmaf(z, c, -5.284190138687e-10f);
    c = fmaf(z, c, 2.087675698787e-08f);
    c = fmaf(z, c, -8.267195767196e-07f);
    c = fmaf(z, c, 3.306878306878e-05f);
    c = fmaf(z, c, -1.388888888889e-03f);
    c = fmaf(z, c, 8.333333333333e-02f);
    return c;
  }
  static WP_FORCEINLINE T ratio(State p, T d) {
    T A = fmaf(-d, coth_series(d), T(.5) - p.sigmoid);
    return divide(p.sigmoid_derivative * fmaf(p.c, A, T(1)), fmaf(-d, A, T(1)));
  }
  static WP_NOINLINE T at_coefficient(State p, T t) {
    T h = fmaf(p.a, t, p.s), d = t * h;
    if (fabsf(d) <= 2)
      return fmaf(h * h, ratio(p, d), p.a * fprime(p));
    T y = fmaf(t, h, p.c);
    if (p.c > 0 && y < 0) {
      T rem = fmaf(y, gate(y), -p.c * p.sigmoid);
      return divide(divide(fmaf(-t, p.s * fprime(p), rem), t), t);
    }
    T dy = y * tailgate(y, p.base) - p.tail_value;
    return p.a * p.base + divide(divide(dy, t) - p.tail_slope * p.s, t);
  }
  // With F(t)=SiLU(q(t)), N=t*F'-2*(F-F(0))+t*F'(0)=t^3 R'.
  static WP_NOINLINE T at_first_derivative(State p, T t) {
    T h = fmaf(p.a, t, p.s), d = t * h, v = fmaf(p.a, t, h), y = fmaf(t, h, p.c);
    if (fabsf(d) <= 2) {
      // R' times K^2 / sigmoid'(c), with j = (d*C)'.
      T C = coth_series(d), A = fmaf(-d, C, T(.5) - p.sigmoid), B = fmaf(p.c, A, T(1));
      T j = fmaf(-d * d, C * C, fmaf(-2.f, C, .25f));
      return h * fmaf(B, fmaf(p.s * h, A, 2 * p.a), -h * v * y * j);
    }
    T e = expf(-fabsf(y)), gd = divide(e, (1 + e) * (1 + e)), z = tailgate(y, p.base);
    T dy = y * z - p.tail_value, slope = z + y * gd;
    return copysignf(T(1), t) * fmaf(t, fmaf(v, slope, p.tail_slope * p.s), -2 * dy);
  }
  static WP_NOINLINE T at_numerator_derivative(State p, T t) {
    T h = fmaf(p.a, t, p.s), d = t * h, y = fmaf(t, h, p.c);
    if (fabsf(d) <= 2) {
      // Reverse the divided difference of SiLU' about y and clear its
      // denominators. W/K = 1-2*sigmoid(y), J/K^2 = sigmoid'(y)/sigmoid'(c).
      // The result is (N'/t^2)*K^3/sigmoid'(c), including its limit at zero.
      T C = coth_series(d), A = fmaf(-d, C, T(.5) - p.sigmoid), K = fmaf(-d, A, T(1));
      T M = fmaf(d * d, C, T(1)), w = 1 - 2 * p.sigmoid;
      T W = fmaf(w, M, -d / 2), J = (M + d / 2) * (M - d / 2);
      T Ar = fmaf(d, fmaf(C, M, -.25f), w / 2);
      T second = fmaf(fmaf(y, W, K), Ar, K * fmaf(-p.c, p.sigmoid_derivative, W));
      return fmaf(p.s * h * h, second, p.a * fmaf(4 * p.a, t, 3 * p.s) * fmaf(y, W, 2 * K) * J);
    }
    T v = fmaf(p.a, t, h), e = expf(-fabsf(y)), gd = divide(e, (1 + e) * (1 + e));
    T slope = tailgate(y, p.base) + y * gd;
    return fmaf(t * v * v, gd * (2 - y * tanhf(y / 2)), p.s * (p.tail_slope - slope));
  }
  static WP_FORCEINLINE T level(State p, T y) {
    T e = expf(-fabsf(y)), inv = divide(1, 1 + e), w = copysignf((1 - e) * inv, y),
      d = e * inv * inv;
    // Divide the third derivative and curvature by the strictly positive gate
    // derivative.
    T g = 2 - y * w;
    return fmaf(fmaf(4 * p.a, y - p.c, p.s * p.s), -w * g - w - 2 * y * d, 6 * p.a * g);
  }
  static WP_FORCEINLINE T centered_residual(State p, T x) {
    if (x < T(.125)) {
      T z = x * x;
      return x * (T(1) / 3 + z * (T(2) / 45 + z * (T(1) / 315 + z * (T(2) / 14175)))) -
             divide(4 * fabsf(p.a), p.s * p.s);
    }
    return -expm1f(-2 * x) - 2 * x * expf(-x) * sqrtf(1 + divide(4 * x * fabsf(p.a), p.s * p.s));
  }
  static WP_FORCEINLINE T constant_coefficient(State p, T t, T h, T, T d, T difference) {
    return divide(fmaf(h, fmaf(d, difference, fprime(p)), -p.s * fprime(p)), t);
  }
