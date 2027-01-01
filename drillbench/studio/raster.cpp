// Which triangle a pixel sees, and the attributes of its corners blended there.
#include <algorithm>
#include <cmath>

// `corner`: column, row and depth of every vertex on the screen. `data`: `each`
// numbers of every vertex. Nearer wins. `label` keeps the number of the triangle, and
// -1 where there is none.
extern "C" void raster(int wide, int high, const double* corner, const double* data,
                       int each, const int* face, int faces, double* depth, int* label,
                       double* out) {
  for (int f = 0; f < faces; ++f) {
    const double* p[3];
    for (int k = 0; k < 3; ++k) p[k] = corner + 3 * face[3 * f + k];
    if (std::min({p[0][2], p[1][2], p[2][2]}) <= 0) continue;  // behind the lens
    const double area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
                        (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    if (std::abs(area) < 1e-12) continue;
    auto span = [&](int a, int most, int& from, int& to) {
      const double low = std::min({p[0][a], p[1][a], p[2][a]});
      const double top = std::max({p[0][a], p[1][a], p[2][a]});
      from = std::max(0, int(std::ceil(std::max(low - 0.5, -1.0))));
      to = std::min(most - 1, int(std::floor(std::min(top - 0.5, double(most)))));
    };
    int left, right, top, bottom;
    span(0, wide, left, right);
    span(1, high, top, bottom);
    for (int y = top; y <= bottom; ++y) {
      for (int x = left; x <= right; ++x) {
        double w[3];
        for (int k = 0; k < 3; ++k) {
          const double *a = p[(k + 1) % 3], *b = p[(k + 2) % 3];
          w[k] = ((b[0] - a[0]) * (y + 0.5 - a[1]) - (x + 0.5 - a[0]) * (b[1] - a[1])) / area;
        }
        if (std::min({w[0], w[1], w[2]}) < -1e-9) continue;  // no gap between neighbours
        // Straight lines in space stay straight on the screen, equal steps do not.
        for (int k = 0; k < 3; ++k) w[k] /= p[k][2];
        const double near = 1 / (w[0] + w[1] + w[2]);
        const int at = y * wide + x;
        if (near >= depth[at]) continue;
        depth[at] = near;
        label[at] = f;
        for (int q = 0; q < each; ++q) {
          double v = 0;
          for (int k = 0; k < 3; ++k) v += w[k] * data[each * face[3 * f + k] + q];
          out[each * at + q] = v * near;
        }
      }
    }
  }
}
