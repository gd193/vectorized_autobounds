// Body of the float32 Warp device function. For each endpoint a of the
// quadratic coefficient, q(t) = c + t*(s + a*t). We need the extrema of
// R(t) = (SiLU(q(t)) - SiLU(c) - t*s*SiLU'(c))/t^2 over the admitted box.
// Interior arguments contribute at the Swish minimum or at a clipping level.
using T = float;
struct Query {
  T c, s, al, au, l, u, yl, yu;
};
struct Result {
  T low, high;
};
struct State {
  T c, s, a;
  T sigmoid, sigmoid_derivative, tail_slope, base, tail_value;
};
struct Swish {
  static WP_FORCEINLINE T divide(T a, T b) {
    $fast_divide_f32
  }
#ifndef __CUDA_ARCH__
  // Warp's host compiler supplies these libm operations as Clang builtins.
  static T expm1f(T x) { return __builtin_expm1f(x); }
  static T copysignf(T x, T y) { return __builtin_copysignf(x, y); }
  static T fminf(T x, T y) { return __builtin_fminf(x, y); }
  static T fmaxf(T x, T y) { return __builtin_fmaxf(x, y); }
  static bool signbit(T x) { return __builtin_signbit(x); }
#endif
  enum Residual { first_derivative, numerator_derivative, curvature_level, centered_stationary };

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
  static WP_FORCEINLINE T disp(State p, T t) { return t * fmaf(p.a, t, p.s); }
  static WP_FORCEINLINE T fprime(State p) { return p.base + p.tail_slope; }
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
    T e = expf(-fabsf(y)), inv = divide(1, 1 + e), w = copysignf((1 - e) * inv, y), d = e * inv * inv;
    // Divide the third derivative and curvature by the strictly positive gate
    // derivative.
    T g = 2 - y * w;
    return fmaf(fmaf(4 * p.a, y - p.c, p.s * p.s), -w * g - w - 2 * y * d, 6 * p.a * g);
  }
  static WP_FORCEINLINE T residual(int kind, State p, T x) {
    if (kind == curvature_level)
      return level(p, x);
    if (kind == centered_stationary) {
      if (x < T(.125)) {
        T z = x * x;
        return x * (T(1) / 3 + z * (T(2) / 45 + z * (T(1) / 315 + z * (T(2) / 14175)))) -
               divide(4 * fabsf(p.a), p.s * p.s);
      }
      return -expm1f(-2 * x) - 2 * x * expf(-x) * sqrtf(1 + divide(4 * x * fabsf(p.a), p.s * p.s));
    }
    if (kind == first_derivative)
      return at_first_derivative(p, x);
    return at_numerator_derivative(p, x);
  }
  static WP_FORCEINLINE bool crosses(T x, T y) { return (x < 0 && y > 0) || (x > 0 && y < 0); }
  static WP_FORCEINLINE T root(int kind, State p, T l, T r, T fl, T fr) {
    int previous = 0;
    for (int i = 0; i < 40; ++i) {
      // Illinois interpolation halves the retained endpoint weight after
      // consecutive replacements. Finish with bisection on difficult roots.
      T m = l / 2 + r / 2;
      if (i < 16) {
        T sec =
            fabsf(fl) < fabsf(fr) ? fmaf(divide(fl, fl - fr), r - l, l) : fmaf(divide(fr, fr - fl), l - r, r);
        if (l < sec && sec < r)
          m = sec;
      }
      if (m == l || m == r)
        return m;
      T v = residual(kind, p, m);
      if (v == 0)
        return m;
      if (signbit(v) == signbit(fl)) {
        l = m;
        fl = v;
        if (previous == 1)
          fr *= T(.5);
        previous = 1;
      } else {
        r = m;
        fr = v;
        if (previous == -1)
          fl *= T(.5);
        previous = -1;
      }
      if (r - l <= T(4.76837158203125e-7) * fabsf(m))
        break;
    }
    return l / 2 + r / 2;
  }
  static WP_FORCEINLINE void add(Result &out, T v) {
    out.low = fminf(out.low, v);
    out.high = fmaxf(out.high, v);
  }
  static WP_FORCEINLINE void include_moving_point(Result &out, Query q, State p, T t) {
    if (t != 0 && q.l <= t && t <= q.u) {
      T d = disp(p, t);
      if (q.yl - q.c <= d && d <= q.yu - q.c)
        add(out, at_coefficient(p, t));
    }
  }
  static WP_FORCEINLINE void level_preimages(State p, T d, T &x, T &y) {
    x = y = INFINITY;
    if (p.a == 0) {
      if (p.s != 0)
        x = divide(d, p.s);
      return;
    }
    if (d == 0) {
      x = 0;
      y = divide(-p.s, p.a);
      return;
    }
    T disc = fmaf(4 * p.a, d, p.s * p.s);
    if (disc >= 0) {
      T k = (p.s + copysignf(sqrtf(disc), p.s)) / 2;
      x = divide(d, k);
      y = divide(-k, p.a);
    }
  }
  static WP_FORCEINLINE void nextcut(T &u, T l, T cut) {
    if (cut > l)
      u = fminf(u, cut);
  }
  // N'' has one sign on [l,u]. Split at the sole possible zero of N',
  // then isolate a zero of N on each monotone piece.
  static WP_FORCEINLINE void refine_monotone(Query q, State p, Result &out, T l, T u) {
    if (!(l < u))
      return;
    T pl = at_numerator_derivative(p, l), pu = at_numerator_derivative(p, u), k = u;
    if (crosses(pl, pu)) {
      k = root(numerator_derivative, p, l, u, pl, pu);
    }
    include_moving_point(out, q, p, k);
    include_moving_point(out, q, p, u);
    for (int j = 0; j < 2; j++) {
      T a = j ? k : l, b = j ? u : k;
      if (a < b) {
        T fl = at_first_derivative(p, a), fu = at_first_derivative(p, b);
        if (crosses(fl, fu)) {
          include_moving_point(out, q, p, root(first_derivative, p, a, b, fl, fu));
        }
      }
    }
  }
  static WP_FORCEINLINE void refine_segment(Query q, State p, Result &out, T l, T r, T yl, T yr,
                                            T gl, T gr) {
    T cut = r;
    if (crosses(gl, gr)) {
      T target;
      if (p.a == 0) {
        constexpr T alpha = T(2.3993572805154675), beta = T(3.435840993535111);
        T mid = yl / 2 + yr / 2;
        target = mid < -alpha ? -beta : mid > alpha ? beta : T(0);
      } else if (yl < yr)
        target = root(curvature_level, p, yl, yr, gl, gr);
      else
        target = root(curvature_level, p, yr, yl, gr, gl);
      T x, y;
      level_preimages(p, target - p.c, x, y);
      nextcut(cut, l, x);
      nextcut(cut, l, y);
    }
    for (int i = 0; i < 2; ++i) {
      refine_monotone(q, p, out, i ? cut : l, i ? r : cut);
    }
  }
  static WP_FORCEINLINE bool screen_segment(Query q, State p, Result &out, T l, T r, T mid, T h,
                                            T yl, T yr, T gl, T gr) {
    if (!h || !gl || !gr)
      return false;
    bool bend = crosses(gl, gr), center = (l == 0 || r == 0);
    if (!bend && center)
      return true;
    T vl = at_first_derivative(p, l), vr = at_first_derivative(p, r);
    if (!vl || !vr)
      return false;
    bool crossing = crosses(vl, vr);
    bool Nleft = signbit(mid) ^ signbit(vl);
    bool Nsecond_left = signbit(mid) ^ signbit(h) ^ signbit(gl);
    // A center endpoint supplies a double zero of N. Otherwise count
    // possible crossings of N' and N using the endpoint derivative signs.
    bool unique = center || (!bend && crossing) || (crossing && Nleft != Nsecond_left);
    if (!unique && !bend && Nleft != Nsecond_left)
      return true;
    if (!unique) {
      T dl = at_numerator_derivative(p, l), dr = at_numerator_derivative(p, r);
      if (!dl || !dr)
        return false;
      int k1 =
          wp::max(0, 1 + static_cast<int>(bend) - static_cast<int>(signbit(dl) == Nsecond_left) -
                         static_cast<int>(signbit(dr) != (Nsecond_left ^ bend)));
      int k = wp::max(0, k1 + 1 - static_cast<int>(Nleft == signbit(dl)) -
                             static_cast<int>((Nleft ^ crossing) != signbit(dr)));
      if (k >= (crossing ? 3 : 2))
        return false;
    }
    if (crossing) {
      bool ismax = vl > 0, upper = p.a == q.au;
      constexpr T minimum = T(-1.2784645427610738);
      bool useful =
          q.al == q.au || (upper == ismax ? fmaxf(yl, yr) >= minimum : fminf(yl, yr) <= minimum);
      T ret = p.a == 0 ? T(0) : divide(-p.s, p.a);
      if (useful && !(p.a != 0 && l < ret && ret < r && ratio(p, 0) != 0))
        include_moving_point(out, q, p, root(first_derivative, p, l, r, vl, vr));
    }
    return true;
  }
  // Keep the four preimages local to the partition step on SM90.
  static WP_NOINLINE T partition_end(State p, T l, T r) {
    constexpr T alpha = T(2.3993572805154675);
    T vertex = p.a != 0 ? divide(-p.s, 2 * p.a) : T(0);
    T x1, y1, x2, y2;
    level_preimages(p, -alpha - p.c, x1, y1);
    level_preimages(p, alpha - p.c, x2, y2);
    nextcut(r, l, 0);
    nextcut(r, l, vertex);
    nextcut(r, l, x1);
    nextcut(r, l, x2);
    nextcut(r, l, y1);
    nextcut(r, l, y2);
    return r;
  }
  static WP_FORCEINLINE void stationary_points(Query q, State p, Result &out) {
    // N'' = t*q'(t)*sigmoid'(q(t))*level(p,q(t)). Split at zero,
    // the vertex, and the preimages of the inflections of SiLU. On each
    // piece q is monotone and level has at most one sign change.
    T l = q.l;
    while (l < q.u) {
      T r = partition_end(p, l, q.u);
      T mid = l / 2 + r / 2;
      T h = fmaf(2 * p.a, mid, p.s);
      T yl = fmaf(l, fmaf(l, p.a, p.s), p.c), yr = fmaf(r, fmaf(r, p.a, p.s), p.c);
      T gl = level(p, yl), gr = level(p, yr);
      if (!screen_segment(q, p, out, l, r, mid, h, yl, yr, gl, gr))
        refine_segment(q, p, out, l, r, yl, yr, gl, gr);
      include_moving_point(out, q, p, r);
      l = r;
    }
  }
  static WP_FORCEINLINE void branch(Query q, State p, Result &out) {
    include_moving_point(out, q, p, q.l);
    include_moving_point(out, q, p, q.u);
    bool flat = p.s == 0;
    bool left = p.s < 0;
    bool limit = flat ? ((q.yl < p.c || q.au >= 0) && (p.c < q.yu || q.al <= 0))
                      : ((q.l < 0 && (left ? p.c < q.yu : p.c > q.yl)) ||
                         (q.u > 0 && (left ? p.c > q.yl : p.c < q.yu)));
    if ((limit || q.l == q.u) && q.yl <= p.c && p.c <= q.yu) {
      T a = p.a;
      if (q.l != q.u && flat && ((p.c == q.yu && a > 0) || (p.c == q.yl && a < 0)))
        a = 0;
      add(out, fmaf(p.s * p.s, ratio(p, 0), a * fprime(p)));
    }
    if (p.a != 0)
      include_moving_point(out, q, p, divide(-p.s, p.a));
    if (p.c == 0) {
      if (p.s != 0 && p.a != 0) {
        T xl = fmaf(divide(p.a, p.s), q.l, T(1)), xu = fmaf(divide(p.a, p.s), q.u, T(1)), x = fmaxf(xl, xu);
        if (x > 1) {
          T k = divide(p.s * p.s, fabsf(p.a)), hi = fminf(k * x * (x - 1), fminf(divide(12, k), cbrtf(divide(144, k))));
          T fhi = residual(centered_stationary, p, hi);
          if (fhi >= 0) {
            T d = root(centered_stationary, p, 0, hi, T(-1), fhi);
            include_moving_point(out, q, p,
                                 divide(copysignf(T(1), p.a) * 2 * d, p.s * (1 + sqrtf(1 + divide(4 * d, k)))));
          }
        }
      }
      return;
    }
    if (p.s != 0 || p.a != 0)
      stationary_points(q, p, out);
  }
  // At a fixed argument level the quotient has just one possible
  // interior stationary point. Include it only if the level is reachable.
  static WP_FORCEINLINE void include_constant_branch(Query q, State p, Result &out, T d, T t, T difference) {
    if (t == 0 || !(q.l <= t && t <= q.u))
      return;
    if (!(t * fmaf(q.al, t, q.s) <= d && d <= t * fmaf(q.au, t, q.s)))
      return;
    T h = divide(d, t), a = divide(h - q.s, t);
    if (fabsf(d) <= T(2))
      add(out, divide(fmaf(h, difference, -p.s * fprime(p)), t));
    else
      add(out,
          divide(divide(difference, t) - p.tail_slope * p.s, t) + p.base * a);
  }
  static WP_FORCEINLINE Result compose(Query q) {
    Result out = {INFINITY, -INFINITY};
    State p = state(q.c, q.s);
    for (int b = 0; b < 2; b++) {
      if (b && q.al == q.au)
        break;
      p.a = b ? q.au : q.al;
      branch(q, p, out);
      for (int j = 0; j < 3; j++) {
        T y = j == 0 ? q.yl : j == 1 ? q.yu : T(-1.2784645427610738);
        if (!isfinite(y) || y < q.yl || y > q.yu)
          continue;
        T d = y - q.c, x, z;
        level_preimages(p, d, x, z);
        // At an endpoint preimage the level value equals the moving value.
        if (q.l <= x && x <= q.u && x != 0)
          add(out, at_coefficient(p, x));
        if (q.l <= z && z <= q.u && z != 0)
          add(out, at_coefficient(p, z));
        if (b == 0) {
          bool near = fabsf(d) <= T(2);
          // Reuse the secant near the center and the asymptote-subtracted change elsewhere.
          T difference = near ? fmaf(d, ratio(p, d), fprime(p)) : y * tailgate(y, p.base) - p.tail_value;
          include_constant_branch(q, p, out, d, q.l, difference);
          include_constant_branch(q, p, out, d, q.u, difference);
          T change = near ? d * difference : difference + p.base * d;
          T slope = fprime(p) * q.s;
          if (slope != 0)
            include_constant_branch(q, p, out, d, divide(2 * change, slope), difference);
        }
      }
    }
    return out;
  }
};
const Result result = Swish::compose({center, slope, lower, upper, left, right, ymin, ymax});
return wp::vec_t<2, float>(result.low, result.high);
