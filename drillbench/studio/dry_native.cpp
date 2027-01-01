// One CPU contact solve for the dry version-4 fixture only.
// The real robot's MuJoCo data are read-only. Just as in Robot.residual,
// kinematics is evaluated on the trial data, never on the accepted pose.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using std::max;
using std::min;
using Vec = std::array<double, 3>;
constexpr double tau = 6.28318530717958647692;
constexpr int capacity = 1024;  // the crop normally holds fewer than 100 cells

Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(Vec a, double x) { return {a[0]*x, a[1]*x, a[2]*x}; }
double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
double norm(Vec a) { return std::sqrt(dot(a,a)); }
Vec times(const double* m, Vec x) {
    Vec y{};
    for (int i=0; i<3; ++i)
        for (int j=0; j<3; ++j) y[i] += m[3*i+j]*x[j];
    return y;
}

// Layouts shared with dry_native.py. All distances in mm unless specified.
struct Stock {
    const mjModel* model;
    const mjData* state;
    mjData* trial;
    const double *xyz, *wear, *price, *compacted, *phi;
    const uint8_t *solid, *soft, *plate;
    int nx, ny, nz, tool;
    double tcp, h, radius, edges, min_edges, u_ref, exponent, ratio,
           min_bite, max_bite, spacing, stiffness, yield_mm;
    Vec base, offset;
};

struct Step {
    double dt, rpm, limit, db_free, compliance, pad;
    Vec tip, axis, guess, free_dx, spring, prev;
    double dv[9], scale[9], J[18], inv[36], bias[6], null[6];
};

struct Cell {
    Vec delta;
    double rest, backlog, room, price;
    int index;
};

struct Result {
    Vec dx, force, support;
    double error, torque, tangential, bite, blocked;
    int count, check_plate, crush;
};

struct Solve {
    const Stock& g;
    const Step& s;
    Cell cells[capacity];
    int n = 0;

    bool crop() {
        const double radius = g.radius + g.h*0.5;
        const int shape[] = {g.nx, g.ny, g.nz};
        int lo[3], hi[3];
        for (int i=0; i<3; ++i) {
            const double x = s.tip[i]-g.xyz[i];
            lo[i] = max(0, int(std::floor((x-radius-s.pad)/g.h)));
            hi[i] = min(shape[i], int(std::ceil((x+radius+s.pad)/g.h))+1);
        }
        for (int x=lo[0]; x<hi[0]; ++x)
        for (int y=lo[1]; y<hi[1]; ++y)
        for (int z=lo[2]; z<hi[2]; ++z) {
            int k = (x*g.ny+y)*g.nz+z;
            if (!g.solid[k] || g.wear[k] >= 1.) continue;
            const double *a = g.xyz+3*k;
            Vec delta = Vec{a[0],a[1],a[2]} - s.tip;
            double rest = g.radius + g.h*(0.5-g.wear[k]);
            if (dot(delta,delta) > (rest+s.pad)*(rest+s.pad)) continue;
            if (n == capacity) return false;
            cells[n++] = {delta, rest, max(0., rest-norm(delta)), 1.-g.wear[k],
                          g.price[k]/(1.-g.compacted[k]), k};
        }
        return true;
    }

    // Common case of Patch.resolve: spherical spaced flutes, or elastic
    // support at rest. Use the reference commit for any plastic collapse.
    bool contact(Vec dx, Result& out, int32_t* indices, double* takes) const {
        Vec force{}, support{};
        const Vec v = dx*(1./s.dt);
        const double h = g.h, omega = tau*s.rpm/60.;
        double torque = 0.;
        int center = -1;
        double lowest = 0.;
        for (int i=0; i<n; ++i) {
            const auto& c = cells[i];
            Vec d = c.delta-dx;
            double length = norm(d), gap = c.rest-length;
            if (gap <= 1e-13) continue;
            Vec normal = d*(-1./max(length,1e-15));
            double take = 0.;
            if (s.rpm > 0.) {
                Vec tangent = cross(s.axis,d);
                const double lever = max(norm(tangent),h/std::sqrt(6.));
                tangent = tangent*(1./lever);
                double speed = omega*lever*0.001;
                double front = -dot(normal,v);
                if (speed+(dot(tangent,v)+g.ratio*front)*0.001 > 0.) {
                    double edges = std::clamp(g.edges*(lever/g.radius),g.min_edges,g.edges);
                    double feed = max(max(0.,front), c.backlog*(s.rpm*edges/60.));
                    double bite = feed*(60000./(s.rpm*edges));
                    double u = g.u_ref*std::pow(std::clamp(bite,g.min_bite,g.max_bite)/0.25,
                                                -g.exponent)*c.price;
                    double extra = std::clamp((bite-150.)*0.001,0.,g.spacing);
                    take = min(c.room, (gap+extra)/h);
                    double ft = u*(take*(h*h*h/s.dt))/speed;
                    Vec traction = (normal*g.ratio-tangent)*ft;
                    force = force+traction;
                    torque += lever*ft;
                    if (indices) {
                        out.tangential += ft;
                        out.bite = max(out.bite,bite);
                        indices[out.count] = c.index;
                        takes[out.count++] = take;
                        // Only these contacts can pass the first screen of
                        // plate.breakthrough. The Python model does the rest.
                        if (d[2]<lowest && traction[2]>0 && d[0]*d[0]+d[1]*d[1]<=0.5*h*h+1e-12) {
                            lowest=d[2];
                            center=c.index;
                        }
                    }
                }
            } else if (g.soft[c.index]) {
                // Pore collapse at rest: same return map as Patch.resolve.
                double phi = g.phi[c.index]/(1.-g.compacted[c.index]);
                double pores = c.room*max(0.,1.-phi);
                take = std::clamp((gap-g.yield_mm)/h,0.,pores);
                if (take>0.) out.crush = 1;
            }

            double blocked = c.room<=take ? 0. : max(0.,gap-h*take);
            support = support+normal*min(blocked,h*max(0.,c.room-take));
            out.blocked = max(out.blocked,blocked);
        }
        // In this fixture each column has just one solid segment.
        // Above R/4 left, plate.breakthrough returns before the load test.
        if (center >= 0 && g.plate[center]) {
            int start = center - center%g.nz;
            double left = 0.;
            for (int k=start; k<start+g.nz; ++k)
                if (g.solid[k]) left += 1.-g.wear[k];
            for (int k=0; k<out.count; ++k)
                if (indices[k]/g.nz==center/g.nz) left -= takes[k];
            out.check_plate = h*left <= g.radius*0.25 + 1.e-10;
        }
        out.force = force;
        out.support = support*g.stiffness;
        out.torque = torque*0.001;
        return out.torque <= s.limit;
    }

    // Map moving-bone increments into the laboratory before computing the
    // six-joint residual. The frame force cancels here (_Lab._lab).
    Vec arm(Vec dx, Vec force) const {
        dx[2] += s.db_free-s.compliance*force[2];
        Vec control = s.spring-times(s.dv,dx);
        double effort[6];
        for (int i=0; i<6; ++i) {
            Vec j{s.J[i],s.J[i+6],s.J[i+12]};
            const auto *limits = g.model->actuator_ctrlrange+2*i;
            double motor = std::clamp(s.bias[i]+s.null[i]+dot(j,control),limits[0],limits[1]);
            effort[i] = motor-s.bias[i]+dot(j,force);
        }
        for (int i=0; i<6; ++i) {
            double acc=0.;
            for (int j=0; j<6; ++j) acc+=s.inv[6*i+j]*effort[j];
            g.trial->qpos[i] = g.state->qpos[i]+s.dt*(g.state->qvel[i]+s.dt*acc);
        }
        mj_kinematics(g.model,g.trial);
        Vec real;
        for (int i=0; i<3; ++i) {
            double p = g.trial->xpos[3*g.tool+i]+g.tcp*g.trial->xmat[9*g.tool+3*i+2];
            real[i] = p*1000.+g.base[i]-g.offset[i]-s.prev[i];
        }
        return times(s.scale,dx-real);
    }

    bool residual(Vec dx, Vec& value) const {
        Result out{};
        if (norm(dx)>s.pad || !contact(dx,out,nullptr,nullptr)) return false;
        value = arm(dx,out.force+out.support);
        return true;
    }

    bool solve(Result& out, int32_t* indices, double* takes) const {
        // Newton with the same 2e-8 mm perturbations as Drive._solve.
        // No commit on failure: SciPy runs the original solver then.
        constexpr double eps=2e-8;
        Vec x=s.guess, f;
        bool ok=residual(x,f);
        if (!ok) { x=s.free_dx; ok=residual(x,f); }
        if (!ok) { x={}; ok=residual(x,f); }
        if (!ok) return false;
        for (int it=0; it<24; ++it) {
            double error=norm(f);
            if (error<1e-9 || (it>=9 && error<1e-8)) {
                out.dx=x;
                out.error=error;
                return contact(x,out,indices,takes);
            }
            Vec j[3];
            for (int i=0; i<3; ++i) {
                Vec q=x, u;
                q[i]+=eps;
                if (!residual(q,u)) return false;
                j[i]=(u-f)*(1./eps);
            }
            const double det=dot(j[0],cross(j[1],j[2]));
            if (!std::isfinite(det) || std::abs(det)<1.e-12) return false;
            Vec delta{dot(f,cross(j[1],j[2])),dot(f,cross(j[2],j[0])),dot(f,cross(j[0],j[1]))};
            // A Newton step can cross a whole cell boundary or the torque
            // limit. Shorten that step without changing the force law.
            bool accepted=false;
            for (double share=1.; share>=1./128.; share*=0.5) {
                Vec trial=x-delta*(share/det), next;
                if (residual(trial,next) && norm(next)<error) {
                    x=trial;
                    f=next;
                    accepted=true;
                    break;
                }
            }
            if (!accepted) return false;
        }
        return false;
    }
};
}  // namespace

extern "C" int dry_solve(const Stock* g, const Step* s, Result* out,
                         int32_t* indices, double* takes) {
    Solve solver{*g,*s,{}};
    *out = {};
    return solver.crop() && solver.solve(*out,indices,takes);
}
extern "C" size_t dry_size(int i) {
    return i==0 ? sizeof(Stock) : i==1 ? sizeof(Step) : sizeof(Result);
}
