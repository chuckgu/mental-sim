// Energy, gradient and the band of the second derivative of the sac in tube.py.
#include <algorithm>
#include <cmath>

namespace {

struct Shape {
  int n, m, roots, size, band;
  int far;                   // nodes between two parts of the wall that may meet
  double rest, along;        // mm between the nodes around and between the slices
  double bend;               // 1/mm, of the relaxed wall
  double ring, line, shear;  // N for a strain of one, per mm of width
  double fold;               // N mm, bending around
  double firm, soft;         // N/mm3, of the wall and of the roots when pressed together
  double wall, root, sink;
  double skin;               // mm over which contact begins, see `press` in tube.py
};

// Two surfaces this far apart, less than zero when they sink into each other. Contact
// begins softly over a thin skin, so that a step sees it coming.
struct Press {
  double e, f, k;
  Press(double gap, double stiff, double skin) : e(0), f(0), k(0) {
    if (gap <= -skin) {
      e = stiff * (gap * gap / 2 + skin * skin / 6);
      f = stiff * gap;
      k = stiff;
    } else if (gap < skin) {
      const double d = skin - gap;
      e = stiff * d * d * d / (12 * skin);
      f = -stiff * d * d / (4 * skin);
      k = stiff * d / (2 * skin);
    }
  }
};

// Lower band of a symmetric matrix, column by column. All blocks are K[i, j], row by row.
struct Band {
  double* k;
  long wide;
  template <int N>
  void add(long i, long j, const double* v, double s = 1) {
    if (i > j) {
      for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b) k[(j + b) * wide + i + a - j - b] += s * v[a * N + b];
    } else if (i < j) {
      for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b) k[(i + a) * wide + j + b - i - a] += s * v[a * N + b];
    } else {
      for (int a = 0; a < N; ++a)
        for (int b = 0; b <= a; ++b) k[(i + b) * wide + a - b] += s * v[a * N + b];
    }
  }
};

double spring(const double* x, long i, long j, double rest, double stiff, double* g, Band* k) {
  double d[3], t[3], v[9], square = 0;
  for (int a = 0; a < 3; ++a) {
    d[a] = x[j + a] - x[i + a];
    square += d[a] * d[a];
  }
  const double length = std::sqrt(square), strain = length / rest - 1;
  for (int a = 0; a < 3; ++a) {
    t[a] = d[a] / length;
    g[j + a] += stiff * strain * t[a];
    g[i + a] -= stiff * strain * t[a];
  }
  if (k) {
    const double s = stiff / rest, turn = 1 - rest / length;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        v[3 * a + b] = s * (t[a] * t[b] + turn * ((a == b) - t[a] * t[b]));
    k->add<3>(i, i, v);
    k->add<3>(j, j, v);
    k->add<3>(i, j, v, -1);
  }
  return 0.5 * rest * stiff * strain * strain;
}

// Shear of the patch between two slices, from the means of its edges.
double patch(const Shape& s, const double* x, const long* at, double* g, Band* k) {
  const double cu[4] = {-1, 1, -1, 1}, cv[4] = {-1, -1, 1, 1};
  double u[3] = {}, v[3] = {}, d[4][3], slip = 0;
  for (int c = 0; c < 4; ++c)
    for (int a = 0; a < 3; ++a) {
      u[a] += cu[c] / (2 * s.rest) * x[at[c] + a];
      v[a] += cv[c] / (2 * s.along) * x[at[c] + a];
    }
  for (int a = 0; a < 3; ++a) slip += u[a] * v[a];
  const double stiff = s.shear * s.rest * s.along;
  for (int c = 0; c < 4; ++c)
    for (int a = 0; a < 3; ++a) {
      d[c][a] = cu[c] / (2 * s.rest) * v[a] + cv[c] / (2 * s.along) * u[a];
      g[at[c] + a] += stiff * slip * d[c][a];
    }
  if (k)
    for (int p = 0; p < 4; ++p)
      for (int q = 0; q <= p; ++q) {
        double w[9];
        const double turn = slip * (cu[p] * cv[q] + cv[p] * cu[q]) / (4 * s.rest * s.along);
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b)
            w[3 * a + b] = stiff * (d[p][a] * d[q][b] + (a == b) * turn);
        k->add<3>(at[p], at[q], w);
      }
  return 0.5 * stiff * slip * slip;
}

// Bending around one slice, and the water outside less the one inside.
double ring(const Shape& s, const double* x, const long* at, double weight, double water,
            double* g, Band* k) {
  const int n = s.n;
  const double stiff = s.fold * weight, hinge = stiff / s.rest, half = 0.5 * water * weight;
  double e = 0;
  thread_local double dx[4096], dy[4096], square[4096], angle[4096], moment[4096];
  for (int j = 0; j < n; ++j) {
    const long i = at[j], after = at[(j + 1) % n];
    dx[j] = x[after] - x[i];
    dy[j] = x[after + 1] - x[i + 1];
    square[j] = dx[j] * dx[j] + dy[j] * dy[j];
    angle[j] = std::atan2(dy[j], dx[j]);
    e += half * (x[i] * x[after + 1] - x[after] * x[i + 1]);
  }
  for (int j = 0; j < n; ++j) {
    double turn = angle[j] - angle[(j + n - 1) % n];
    turn -= 2 * M_PI * std::floor((turn + M_PI) / (2 * M_PI));
    moment[j] = stiff * (turn / s.rest - s.bend);
    e += 0.5 * s.rest * moment[j] * moment[j] / stiff;
  }
  const double quarter[4] = {0, half, -half, 0};
  for (int j = 0; j < n; ++j) {
    const int p = (j + n - 1) % n, q = (j + 1) % n;
    const long here = at[j], before = at[p], after = at[q];
    const double c[2] = {-dy[j] / square[j], dx[j] / square[j]};
    const double b[2] = {-dy[p] / square[p], dx[p] / square[p]};
    const double f = moment[j] - moment[q];
    for (int a = 0; a < 2; ++a) {
      g[here + a] -= f * c[a];
      g[after + a] += f * c[a];
    }
    g[here] += half * (x[after + 1] - x[before + 1]);
    g[here + 1] += half * (x[before] - x[after]);
    if (!k) continue;
    const double w = f / (square[j] * square[j]);
    const double one = 2 * dx[j] * dy[j] * w, two = (dy[j] * dy[j] - dx[j] * dx[j]) * w;
    const double v[4] = {one + 2 * hinge * c[0] * c[0], two + 2 * hinge * c[0] * c[1],
                         two + 2 * hinge * c[1] * c[0], -one + 2 * hinge * c[1] * c[1]};
    k->add<2>(here, here, v);
    k->add<2>(after, after, v);
    k->add<2>(here, after, v, -1);
    const double z[4] = {-hinge * c[0] * b[0], -hinge * c[0] * b[1],
                         -hinge * c[1] * b[0], -hinge * c[1] * b[1]};
    const double both[4] = {2 * z[0], z[1] + z[2], z[1] + z[2], 2 * z[3]};
    k->add<2>(after, here, z);
    k->add<2>(after, before, z, -1);
    k->add<2>(here, here, both, -1);
    k->add<2>(here, before, z);
    k->add<2>(here, after, quarter);
  }
  return e;
}

// A point against the edge between two nodes of the wall.
double meet(const double* x, long here, long one, long two, double near, double stiff,
            double skin, double* g, Band* k) {
  const double cx = x[here] - x[one], cy = x[here + 1] - x[one + 1];
  const double dx = x[two] - x[one], dy = x[two + 1] - x[one + 1];
  const double t = std::clamp((cx * dx + cy * dy) / (dx * dx + dy * dy), 0.0, 1.0);
  const double rx = cx - t * dx, ry = cy - t * dy, far = std::hypot(rx, ry);
  if (far >= near + skin) return 0;
  const double u[2] = {rx / std::max(far, 1e-9), ry / std::max(far, 1e-9)};
  const Press press(far - near, stiff, skin);
  const double f = press.f, share[3] = {1, t - 1, -t};
  const long at[3] = {here, one, two};
  for (int p = 0; p < 3; ++p)
    for (int a = 0; a < 2; ++a) g[at[p] + a] += share[p] * f * u[a];
  if (k) {
    const double uu[4] = {u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]};
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q <= p; ++q)
        k->add<2>(at[p], at[q], uu, press.k * share[p] * share[q]);
  }
  return press.e;
}

double contacts(const Shape& s, const double* x, const long* at, long roots, double weight,
                double* g, Band* k) {
  const int n = s.n;
  const double firm = s.firm * s.rest * weight, soft = s.soft * s.rest * weight;
  double e = 0;
  thread_local double ax[4096], ay[4096], side[4096];
  for (int j = 0; j < n; ++j) ax[j] = x[at[j]], ay[j] = x[at[j] + 1];
  for (int j = 0; j < n; ++j) {  // a string stretches the sides next to it
    const int next = (j + 1) % n;
    side[j] = std::hypot(ax[next] - ax[j], ay[next] - ay[j]);
  }
  auto against = [&](long here, int self, double near, double stiff) {
    const double px = x[here], py = x[here + 1], close = near + s.skin;
    thread_local unsigned char hit[4096];
    for (int j = 0; j < n; ++j)
      hit[j] = (std::abs(px - ax[j]) < close + side[j]) &
               (std::abs(py - ay[j]) < close + side[j]);
    for (int j = 0; j < n; ++j) {
      if (!hit[j]) continue;
      if (self >= 0) {  // nearer ones are held apart by bending
        const int gap = std::min((j - self + n) % n, (self - j - 1 + n) % n);
        if (gap < s.far) continue;
      }
      e += meet(x, here, at[j], at[(j + 1) % n], near, stiff, s.skin, g, k);
    }
  };
  for (int i = 0; i < n; ++i) against(at[i], i, s.wall, firm);
  for (int r = 0; r < s.roots; ++r) {
    const long here = roots + 2 * r;
    against(here, -1, (s.root + s.wall) / 2, soft);
    e += s.sink * weight * x[here + 1];
    g[here + 1] += s.sink * weight;
    for (int q = 0; q < r; ++q) {
      const long there = roots + 2 * q;
      const double dx = x[here] - x[there], dy = x[here + 1] - x[there + 1];
      const double far = std::max(std::hypot(dx, dy), 1e-9);
      if (far >= s.root + s.skin) continue;
      const Press press(far - s.root, soft, s.skin);
      const double u[2] = {dx / far, dy / far}, f = press.f;
      e += press.e;
      for (int a = 0; a < 2; ++a) g[here + a] += f * u[a], g[there + a] -= f * u[a];
      if (!k) continue;
      const double uu[4] = {u[0] * u[0], u[0] * u[1], u[1] * u[0], u[1] * u[1]};
      k->add<2>(here, here, uu, press.k);
      k->add<2>(there, there, uu, press.k);
      k->add<2>(here, there, uu, -press.k);
    }
  }
  return e;
}

}  // namespace

// The entries of the band that are not zero, and all of it in single precision. There is
// room for `most` of them. More are counted, not kept.
extern "C" long gather(const double* k, long n, long wide, long most, float* single,
                       int* row, int* column, double* value) {
  long count = 0;
  for (long j = 0; j < n; ++j)
    for (long r = 0; r < wide; ++r) {
      const double v = k[j * wide + r];
      single[j * wide + r] = static_cast<float>(v);
      if (v == 0) continue;
      if (count < most) row[count] = j + r, column[count] = j, value[count] = v;
      ++count;
    }
  return count;
}

// The symmetric matrix of these entries times `p`.
extern "C" void times(long count, const int* row, const int* column, const double* value,
                      const double* p, double* out) {
  for (long i = 0; i < count; ++i) {
    const long r = row[i], c = column[i];
    out[r] += value[i] * p[c];
    if (r != c) out[c] += value[i] * p[r];
  }
}

// `weight`: mm of the spine that each slice stands for.
extern "C" double tube(const Shape* shape, const long* node, const double* weight,
                       const double* water, const double* x, double* g, double* k) {
  const Shape& s = *shape;
  Band band{k, s.band + 1L}, *to = k ? &band : nullptr;
  double e = 0;
  for (int i = 0; i < s.m; ++i) {
    const long* at = node + static_cast<long>(i) * s.n;
    for (int j = 0; j < s.n; ++j) {
      const int after = (j + 1) % s.n;
      e += spring(x, at[j], at[after], s.rest, s.ring * weight[i], g, to);
      if (i + 1 == s.m) continue;
      e += spring(x, at[j], at[j + s.n], s.along, s.line * s.rest, g, to);
      const long four[4] = {at[j], at[after], at[j + s.n], at[after + s.n]};
      e += patch(s, x, four, g, to);
    }
    e += ring(s, x, at, weight[i], water[i], g, to);
    e += contacts(s, x, at, static_cast<long>(i) * s.size + 3L * s.n, weight[i], g, to);
  }
  return e;
}
