// Project a continuous triangular graph onto a rectangular finite-volume grid.
// A single triangle intersected by four half spaces has at most seven vertices.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
struct Vertex {
    double x, y, z;
    double at(int dim) const { return dim == 0 ? x : y; }
};
struct Polygon {
    std::array<Vertex, 8> v{};
    int n = 0;
    bool add(Vertex p) {
        if (n == int(v.size())) return false;
        v[n++] = p;
        return true;
    }
    bool clip(int axis, double plane, int direction) {
        if (!n) return true;
        Polygon polygon;
        auto a = v[n-1];
        for (int j = 0; j < n; ++j) {
            auto b = v[j];
            double da = direction * (a.at(axis)-plane);
            double db = direction * (b.at(axis)-plane);
            if ((da>0 && db<0) || (da<0 && db>0)) {
                double t = da/(da-db);
                Vertex p{axis==0 ? plane : a.x+t*(b.x-a.x),
                         axis==1 ? plane : a.y+t*(b.y-a.y), a.z+t*(b.z-a.z)};
                if (!polygon.add(p)) return false;
            }
            if (db<=0 && !polygon.add(b)) return false;
            a = b;
        }
        *this = polygon;
        return true;
    }
};

// Integrate max(z - surface, 0) over a segment or triangle. Differences
// across consecutive planes give side area or volume. The derivative in
// the triangle case is the open area on the horizontal face itself.
void side(double *dst, int nz, const double *z, double len, double a, double b) {
    if (a>b) std::swap(a,b);
    double last = 0;
    for (int k = 0; k <= nz; ++k) {
        double h = z[k], now = 0;
        if (h>=b) now = h-0.5*(a+b);
        else if (h>a) now = 0.5*(h-a)*(h-a)/(b-a);
        if (k) dst[k-1] += len*(now-last);
        last = now;
    }
}

void volume(double *dst, double *face, int nz, const double *z,
            double area, double a, double b, double c) {
    if (a>b) std::swap(a,b);
    if (b>c) std::swap(b,c);
    if (a>b) std::swap(a,b);
    double last = 0;
    for (int k = 0; k <= nz; ++k) {
        double h = z[k], now = 0, fraction = 0;
        if (h>a) {
            if (h<b) {
                fraction = (h-a)/(b-a) * ((h-a)/(c-a));
                now = (h-a)*fraction/3;
            } else if (h<c) {
                double dry = (c-h)/(c-b) * ((c-h)/(c-a));
                fraction = 1-dry;
                now = ((h-a)+(h-b)+(h-c)+(c-h)*dry)/3;
            } else {
                fraction = 1;
                now = ((h-a)+(h-b)+(h-c))/3;
            }
        }
        face[k] += area*fraction;
        if (k) dst[k-1] += area*(now-last);
        last = now;
    }
}

struct Range {
    int first, end;
    Range(int count, const double *edges, double a, double b, double c) {
        auto from = std::upper_bound(edges,edges+count+1,std::min({a,b,c}));
        auto to = std::lower_bound(edges,edges+count+1,std::max({a,b,c}));
        first = std::max(0, int(from-edges)-1);
        end = std::min(count,int(to-edges));
    }
};
} // namespace

// Output layers 0..4 hold volume, x-, x+, y-, y+ for the same cell.
// The caller verifies independently computed areas on both sides of a face.
extern "C" int wet_cells(int nx, int ny, int nz, int count,
                         const double *x, const double *y, const double *z,
                         const double *tri, double *layers, double *top) {
    if (nx<=0 || ny<=0 || nz<=0 || count<=0) return 1;
    const size_t stride = size_t(nx)*ny*nz;
    for (int t=0; t<count; ++t, tri+=9) {
        Polygon src;
        for (int u=0; u<9; u+=3) src.add({tri[u],tri[u+1],tri[u+2]});
        Range ix(nx,x,tri[0],tri[3],tri[6]), iy(ny,y,tri[1],tri[4],tri[7]);
        for (int i=ix.first; i<ix.end; ++i) {
            auto strip = src;
            if (!strip.clip(0,x[i],-1) || !strip.clip(0,x[i+1],1)) return 2;
            for (int j=iy.first; j<iy.end; ++j) {
                auto p = strip;
                if (!p.clip(1,y[j],-1) || !p.clip(1,y[j+1],1)) return 2;
                if (p.n<3) continue;
                const size_t col = size_t(i)*ny+j;
                double *v = layers + col*nz;
                bool inside = false;
                auto a=p.v[0];
                for (int l=1; l+1<p.n; ++l) {
                    auto b=p.v[l], c=p.v[l+1];
                    double area=0.5*((b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x));
                    if (area < -1.e-13) return 3;
                    if (area<=0) continue;
                    inside = true;
                    volume(v,top+col*(nz+1),nz,z,area,a.z,b.z,c.z);
                }
                if (!inside) continue;
                a = p.v[p.n-1];
                for (int l=0; l<p.n; ++l) {
                    auto b=p.v[l];
                    if (a.x==b.x && (a.x==x[i] || a.x==x[i+1])) {
                        side(v+(a.x==x[i]?1:2)*stride,nz,z,std::abs(a.y-b.y),a.z,b.z);
                    }
                    if (a.y==b.y && (a.y==y[j] || a.y==y[j+1])) {
                        side(v+(a.y==y[j]?3:4)*stride,nz,z,std::abs(a.x-b.x),a.z,b.z);
                    }
                    a=b;
                }
            }
        }
    }
    return 0;
}
