// Double-precision moving cut on CPU. Distances in mm, time in s, energy in J.
// The thermal field cannot change the mechanical recording or the policy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;

enum Meter { INPUT, CHIPS, VAPOR, TOOL, AIR, WATER, EFFLUENT, STORED, BATH_C, LOCAL_MAX };
enum Setting {
    H,
    INITIAL,
    INLET,
    FILM,
    BATH_CAP,
    REPLACEMENT,
    BONE_SHARE,
    BULK_SHARE,
    SCALE,
    FINAL_PART
};

struct Plate {
    int n, z, stride[3], extent[3];
    const double *p, *capacity, *conductivity;
    double *temp, *left, *latent, *meter;
    vector<double> inverse, exchange, slope, edge[3];
    vector<int> skin, slot;
    double last_dt = 0;

    Plate(int nx, int ny, int nz, const double *params, const double *cell_capacity,
          const double *k, double *t, double *f, double *budget, double *ledger)
        : n(nx * ny * nz), z(nz), stride{ny * nz, nz, 1}, extent{nx, ny, nz}, p(params),
          capacity(cell_capacity), conductivity(k), temp(t), left(f), latent(budget),
          meter(ledger), inverse(n), exchange(n), slope(n), slot(n, -1) {
        for (int a = 0; a < 3; ++a) edge[a].resize(n);
        for (int i = 0; i < n; ++i)
            inverse[i] = left[i] > 0 ? 1 / (capacity[i] * left[i]) : 0;
    }

    int neighbor(int i, int a, int d) const {
        int x = (i / stride[a]) % extent[a] + d;
        return x < 0 || x >= extent[a] ? -1 : i + d * stride[a];
    }

    // Two equal fills scale the whole face by their common fraction.
    // At a flat receding face the thickness of the last cell shortens.
    // This is an approximation for oblique interfaces with unresolved normals.
    void weight(int i, int j, int a, double dt) {
        if (!left[i] || !left[j]) {
            edge[a][i] = 0;
            return;
        }
        double aperture = std::max(left[i], left[j]);
        double g = 2 * p[H] * aperture * aperture /
                   (left[i] / conductivity[i] + left[j] / conductivity[j]);
        double rate = inverse[i] + inverse[j];
        edge[a][i] = -std::expm1(-0.5 * dt * g * rate) / rate;
    }

    // Top and cut faces exchange heat. The lateral and canal boundaries
    // are insulated. The magnitude accounts for staircase orientation.
    void surface(int i, double dt) {
        double square = 0;
        if (left[i] > 0) {
            for (int a = 0; a < 3; ++a) {
                for (int d : {-1, 1}) {
                    int j = neighbor(i, a, d);
                    if (j < 0 && !(a == 2 && d > 0)) continue;
                    if (j >= 0 && left[j] > 0) continue;
                    // A partially retained outer slice covers the full cell
                    // behind it. Assign this face to the outer material only.
                    const int back = neighbor(i, a, -d);
                    const double area =
                        back >= 0 ? std::max(left[i], left[back]) : left[i];
                    square += area * area;
                }
            }
        }
        if (square == 0) {
            if (slot[i] >= 0) {
                int back = skin.back();
                slot[back] = slot[i];
                skin[slot[i]] = back;
                skin.pop_back();
                slot[i] = -1;
            }
            return;
        }
        if (slot[i] < 0) {
            slot[i] = int(skin.size());
            skin.push_back(i);
        }
        double film = p[FILM];
        double g = std::sqrt(square) * p[H] * p[H] * film /
                   (1 + film * left[i] * p[H] * 0.5 / conductivity[i]);
        exchange[i] = -std::expm1(-dt * g * inverse[i]) / inverse[i];
    }

    void rebuild(double dt) {
        for (int i = 0; i < n; ++i) {
            for (int a = 0; a < 3; ++a) {
                int j = neighbor(i, a, 1);
                if (j >= 0) weight(i, j, a, dt);
            }
            surface(i, dt);
        }
        last_dt = dt;
    }

    void refresh(int i, double dt) {
        surface(i, dt);
        for (int a = 0; a < 3; ++a) {
            int j = neighbor(i, a, -1);
            if (j >= 0) {
                weight(j, i, a, dt);
                surface(j, dt);
            }
            j = neighbor(i, a, 1);
            if (j >= 0) {
                weight(i, j, a, dt);
                surface(j, dt);
            }
        }
    }

    // Each color consists of disjoint pairs. Across row boundaries the
    // coefficients are zero. Reverse all sweeps on alternate intervals.
    void conduct(int a, int color) {
        const int s = stride[a];
        const double *w = edge[a].data();
        for (int lo = color * s; lo < n - s; lo += 2 * s) {
            const int hi = std::min(lo + s, n - s);
            for (int i = lo; i < hi; ++i) {
                double q = w[i] * (temp[i + s] - temp[i]);
                temp[i] += q * inverse[i];
                temp[i + s] -= q * inverse[i + s];
            }
        }
    }

    void evaporate(int i) {
        if (temp[i] > 100 && latent[i] > 0 && left[i] > 0) {
            double q = std::min(latent[i], (temp[i] - 100) * capacity[i] * left[i]);
            latent[i] -= q;
            meter[VAPOR] += q;
            temp[i] -= q * inverse[i];
        }
    }

    // Reconstruct the heat of the slice leaving on the open side. Its
    // centroid is half the retained width away from the old cell center.
    // The first moment uses the fuller neighbor on each inward axis.
    double gradient(int i) const {
        double sum = 0, denom = 0;
        for (int a = 0; a < 3; ++a) {
            int lo = neighbor(i, a, -1), hi = neighbor(i, a, 1);
            double below = lo < 0 ? left[i] : left[lo];
            double above = hi < 0 ? (a == 2 ? 0. : left[i]) : left[hi];
            double diff = below - above;
            int j = diff > 0 ? lo : hi;
            if (j >= 0 && diff != 0 && left[j] > 0) {
                sum += std::abs(diff) * (temp[i] - temp[j]) / (left[i] + left[j]);
                denom += std::abs(diff);
            }
        }
        if (denom == 0 || !left[i]) return 0;
        double s = sum / denom;
        // Limit the extrapolated chip to the initially coldest reservoir
        // and to the phase boundary if the source cell still contains water.
        if (latent[i] > 0) s = std::min(s, (100 - temp[i]) / left[i]);
        return std::max(s, (std::min(p[INITIAL], p[INLET]) - temp[i]) / left[i]);
    }

    void cut(int i, double target, double part) {
        double old = left[i];
        if (old <= 0 || target > old) throw std::domain_error("Reversed cut");
        double next = part == 1. ? target : old + (target - old) * part;
        // Floating point residue in a fully removed voxel is below 4e-15.
        if (next < 1.e-13) next = 0;
        if (next != old) {
            double chip = temp[i] + next * slope[i];
            meter[CHIPS] += capacity[i] * (old - next) * (chip - p[INITIAL]);
            temp[i] -= (old - next) * slope[i];
            latent[i] *= next / old;
            left[i] = next;
            inverse[i] = next > 0 ? 1 / (capacity[i] * next) : 0;
            if (!next) temp[i] = p[INITIAL];
        }
    }

    void fluid(double non_bone, double dt) {
        double bulk = non_bone * p[BULK_SHARE];
        meter[TOOL] += non_bone - bulk;
        double boundary = 0;
        for (int i : skin) {
            double q = (temp[i] - meter[BATH_C]) * exchange[i];
            temp[i] -= q * inverse[i];
            boundary += q;
        }
        if (p[BATH_CAP] == 0) {
            meter[AIR] += boundary;
            return;
        }
        // Exact integrated balance of a well-mixed bath with the
        // interval-average heat flux, including advective enthalpy loss.
        double gain = boundary + bulk;
        meter[WATER] += gain;
        double a = dt * p[REPLACEMENT];
        double change = -std::expm1(-a);
        double kept = (a > 0 ? change / a : 1.);
        // Store excess energy directly. Accumulating absolute Celsius
        // loses the small increments near the inlet temperature.
        double advected = meter[STORED] * change;
        meter[EFFLUENT] += advected + (1 - kept) * gain;
        meter[STORED] += kept * gain - advected;
        meter[BATH_C] = p[INLET] + meter[STORED] / p[BATH_CAP];
    }

    void measure(double *out) const {
        double peak = -1.e30, outside = peak;
        int which = -1;
        for (int i = 0; i < n; i += z) {
            if (temp[i] > peak && left[i] > 0) {
                peak = temp[i];
                which = i / z;
            }
        }
        for (int i : skin) outside = std::max(outside, temp[i]);
        if (which < 0 || skin.empty() || !std::isfinite(peak + outside + meter[BATH_C]))
            throw std::domain_error("No surface to read");
        out[0] = peak;
        out[1] = outside;
        out[2] = meter[BATH_C];
        out[3] = which;
    }

    void step(const int *ix, const double *remain, const double *heat, int64_t start,
              int64_t stop, double part, double dt, bool reverse, double *out) {
        if (dt != last_dt) rebuild(dt);
        // Material leaving without any local work is detached at entry.
        // Use the pre-existing temperature (including for a broken plate).
        // A zero-power control keeps the timing of the recorded driven cut.
        bool detached = false;
        for (auto j = start; j < stop; ++j) {
            if (heat[j] == 0) {
                slope[ix[j]] = gradient(ix[j]);
                detached = true;
            }
        }
        if (detached) {
            for (auto j = start; j < stop; ++j)
                if (heat[j] == 0) cut(ix[j], remain[j], part);
            for (auto j = start; j < stop; ++j)
                if (heat[j] == 0) refresh(ix[j], dt);
        }
        double source = 0;
        for (auto j = start; j < stop; ++j) {
            if (heat[j] == 0) continue;
            double q = part * heat[j] * p[SCALE];
            source += q;
            int i = ix[j];
            temp[i] += q * p[BONE_SHARE] * inverse[i];
            evaporate(i);
            meter[LOCAL_MAX] = std::max(meter[LOCAL_MAX], temp[i]);
        }
        meter[INPUT] += source;
        for (int c = 0; c < 6; ++c) {
            int pair = reverse ? c : 5 - c;
            conduct(pair / 2, pair % 2);
        }
        for (auto j = start; j < stop; ++j) evaporate(ix[j]);
        for (auto j = start; j < stop; ++j) {
            int i = ix[j];
            if (heat[j] > 0 && remain[j] != left[i]) slope[i] = gradient(i);
        }
        for (auto j = start; j < stop; ++j)
            if (heat[j] > 0) cut(ix[j], remain[j], part);
        for (auto j = start; j < stop; ++j) refresh(ix[j], dt);

        for (int c = 0; c < 6; ++c) {
            int pair = reverse ? 5 - c : c;
            conduct(pair / 2, pair % 2);
        }
        for (int i = 0; i < n; ++i) evaporate(i);
        fluid(source * (1. - p[BONE_SHARE]), dt);
        measure(out);
    }
};
} // namespace

extern "C" int drill_heat(int nx, int ny, int nz, int steps, int parity, const double *p,
                          const double *capacity, const double *k, double *temperature,
                          double *left, double *latent, double *ledger,
                          const double *clock, const int64_t *offset, const int *ix,
                          const double *remain, const double *heat, double *samples) {
    try {
        Plate plate(nx, ny, nz, p, capacity, k, temperature, left, latent, ledger);
        for (int i = 0; i < steps; ++i) {
            double part = i == steps - 1 ? p[FINAL_PART] : 1.;
            plate.step(ix, remain, heat, offset[i], offset[i + 1], part, clock[i] * part,
                       (parity + i) % 2, samples + 4 * i);
        }
    } catch (const std::domain_error &) {
        return 1;
    } catch (...) {
        return 2;
    }
    return 0;
}
