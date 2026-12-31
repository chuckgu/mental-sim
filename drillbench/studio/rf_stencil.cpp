// Cell-centred, real-conductivity, finite volume solve for one bipolar probe.
// All conductances below omit the common pitch in metres. The physical scale
// is restored for the final impedance. One cell of padding has zero weight.
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {
using Vec = std::vector<double>;
constexpr double relax = 0.72;

struct Level {
    int nx, ny, nz, sy, sx, len, end;
    Vec gx, gy, gz, pin, diag, inv, tmp, res, sol;
    std::unique_ptr<Level> coarse;

    Level(int a, int b, int c)
        : nx(a), ny(b), nz(c), sy(nz+2), sx((ny+2)*sy),
          len((nx+2)*sx), end(len-sx), gx(len), gy(len), gz(len),
          pin(len), diag(len), inv(len), tmp(len), res(len), sol(len) {
        if (std::max({nx, ny, nz}) > 5)
            coarse = std::make_unique<Level>((nx+1)/2, (ny+1)/2, (nz+1)/2);
    }
    int index(int i, int j, int k) const { return sx*i + sy*j + k; }

    // Positive face conductances, stored once. Inactive sites and the
    // transverse padding have no incident edges. The stride-one loop thus
    // handles holes, outer walls and insulating parts of the head identically.
    double neighbours(const Vec& v, int i) const {
        return (gx[i]*v[i+sx] + gx[i-sx]*v[i-sx])
             + (gy[i]*v[i+sy] + gy[i-sy]*v[i-sy])
             + (gz[i]*v[i+1]  + gz[i-1]*v[i-1]);
    }

    void assemble() {
        for (int p=sx; p<end; ++p) {
            diag[p] = pin[p] + gx[p] + gx[p-sx] + gy[p] + gy[p-sy] + gz[p] + gz[p-1];
            inv[p] = diag[p]>0 ? relax/diag[p] : 0.0;
        }
        if (!coarse) return;
        Level& c=*coarse;
        // A larger centre spacing halves a crossing conductance in the
        // approximate coarse operator. The fine-grid equation never changes.
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) for(int k=1;k<=nz;++k) {
            int p=index(i,j,k), q=c.index((i+1)/2,(j+1)/2,(k+1)/2);
            c.pin[q]+=pin[p];
            if(!(i&1)) c.gx[q]+=0.5*gx[p];
            if(!(j&1)) c.gy[q]+=0.5*gy[p];
            if(!(k&1)) c.gz[q]+=0.5*gz[p];
        }
        c.assemble();
    }

    void precondition(const Vec& rhs, Vec& x) {
        // Symmetric V-cycle. Restriction is exactly the transpose of
        // piecewise-constant prolongation. Inactive corrections are zeroed.
        for(int p=sx;p<end;++p) x[p]=inv[p]*rhs[p];
        if(!coarse) {
            for(int sweep=0;sweep<8;++sweep) {
                for(int p=sx;p<end;++p)
                    tmp[p]=(1-relax)*x[p]+inv[p]*(rhs[p]+neighbours(x,p));
                x.swap(tmp);
            }
            return;
        }
        Level& c=*coarse;
        for(int p=sx;p<end;++p)
            tmp[p]=(1-relax)*rhs[p]+neighbours(x,p);
        for(int i=1;i<=c.nx;++i) for(int j=1;j<=c.ny;++j) for(int k=1;k<=c.nz;++k) {
            int p=index(2*i-1,2*j-1,2*k-1);
            c.res[c.index(i,j,k)]=
                ((tmp[p]+tmp[p+1])+(tmp[p+sy]+tmp[p+sy+1]))+
                ((tmp[p+sx]+tmp[p+sx+1])+(tmp[p+sx+sy]+tmp[p+sx+sy+1]));
        }
        c.precondition(c.res,c.sol);
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {
            int p=index(i,j,0), q=c.index((i+1)/2,(j+1)/2,0);
            for(int k=1;k<=nz;++k)
                tmp[p+k]=(diag[p+k]>0) ? x[p+k]+c.sol[q+(k+1)/2] : 0.0;
        }
        for(int p=sx;p<end;++p)
            x[p]=(1-relax)*tmp[p]+inv[p]*(rhs[p]+neighbours(tmp,p));
    }

    double residual(const Vec& b, const Vec& x, Vec& r) const {
        double norm=0;
        for(int p=sx;p<end;++p) {
            r[p]=b[p]-diag[p]*x[p]+neighbours(x,p);
            norm+=std::abs(r[p]);
        }
        return norm;
    }

    double dot(const Vec& x, const Vec& y) const {
        double s=0;
        for(int p=sx;p<end;++p) s+=x[p]*y[p];
        return s;
    }

    int solve(const Vec& b, Vec& x) {
        Vec d(len), ad(len);
        double norm=residual(b,x,res);
        double last=0, target=0;
        double best=1e-8;
        int stale=0;
        for (int n=0; n<4000; ++n) {
            if(n==0 || norm<=target) {
                // Verify using a freshly evaluated residual. A warm start
                // can already solve the new problem at the requested accuracy.
                double current=0;
                for(int p=sx;p<end;++p) current+=b[p]*(1.0-x[p]);
                if(n) norm=residual(b,x,res);
                if(current>0 && norm<=1e-9*current) return n;
                target=std::max(current,0.0)*1e-9;
                last=0;
            }
            precondition(res,sol);
            double rz=dot(res,sol);
            double beta=last>0 ? rz/last : 0.;
            last=rz;
            for(int p=sx;p<end;++p) d[p]=sol[p]+beta*d[p];
            double den=0;
            for(int p=sx;p<end;++p) {
                ad[p]=diag[p]*d[p]-neighbours(d,p);
                den+=d[p]*ad[p];
            }
            if(!(den>0 && rz>0)) return -2;
            double alpha=rz/den;
            norm=0;
            for(int p=sx;p<end;++p) {
                x[p]+=alpha*d[p];
                res[p]-=alpha*ad[p];
                norm+=std::abs(res[p]);
            }
            if(!std::isfinite(norm)) return -3;
            // Sample the entire last 1% of the iteration budget, not only
            // restart iterations. The two sets can alternate near roundoff.
            if(n>=3960) {
                double current=0;
                for(int p=sx;p<end;++p) current+=b[p]*(1.-x[p]);
                double full=residual(b,x,ad);
                if(current>0 && full<1e-8*current) {
                    double ratio=full/current;
                    if(ratio<best) { best=ratio; stale=0; }
                    else ++stale;
                } else stale=0;
            }
        }
        // A dry contact can reduce the physical current until rounding
        // in the voltage differences dominates. At the iteration limit,
        // reject a still-improving solve or one outside the plateau bound.
        if(stale>=3) {
            double current=0;
            for(int p=sx;p<end;++p) current+=b[p]*(1.-x[p]);
            norm=residual(b,x,res);
            if(current>0 && norm<1e-8*current && norm/current>=best)
                return 4000;
        }
        return -4;
    }
};

double edge(double a,double b) {
    return (a>0 && b>0) ? 2.*a*b/(a+b) : 0.;
}
}

extern "C" int solve_rf(int nx,int ny,int nz,const double* sigma,
                        const signed char* plus,const signed char* minus,
                        double* potential,double* heat,double* result) noexcept {
    if(nx<=0 || ny<=0 || nz<=0 || nx>256 || ny>256 || nz>256) return -1;
    try {
        Level a(nx,ny,nz);
        Vec b(a.len), x(a.len);
        int stride=ny*nz;
        for(int i=0;i<nx;++i) for(int j=0;j<ny;++j) for(int k=0;k<nz;++k) {
            int q=i*stride+j*nz+k, p=a.index(i+1,j+1,k+1);
            double s=sigma[q];
            if(!(s>0)) continue;
            x[p]=potential[q];
            b[p]=2*s*plus[q];
            a.pin[p]=2*s*(plus[q]+minus[q]);
            if(i+1<nx) a.gx[p]=edge(s,sigma[q+stride]);
            if(j+1<ny) a.gy[p]=edge(s,sigma[q+nz]);
            if(k+1<nz) a.gz[p]=edge(s,sigma[q+1]);
        }
        a.assemble();
        int iterations=a.solve(b,x);
        if(iterations<0) return iterations;
        double pos=0, neg=0, power=0, imbalance=0;
        for(int i=0;i<nx;++i) for(int j=0;j<ny;++j) for(int k=0;k<nz;++k) {
            int q=i*stride+j*nz+k, p=a.index(i+1,j+1,k+1);
            double s=sigma[q], v=x[p];
            if(!(s>0)) continue;
            if(!(v>=-1e-6 && v<=1.+1e-6)) return -5;
            potential[q]=v;
            const double ip=2*s*plus[q]*(1-v), im=2*s*minus[q]*v;
            pos+=ip;
            neg+=im;
            double balance=im-ip, squared=0;
            auto add=[&](int t, double g) {
                const double current=g*(v-x[t]);
                squared+=current*current;
                balance+=current;
            };
            add(p+a.sx,a.gx[p]); add(p-a.sx,a.gx[p-a.sx]);
            add(p+a.sy,a.gy[p]); add(p-a.sy,a.gy[p-a.sy]);
            add(p+1,a.gz[p]); add(p-1,a.gz[p-1]);
            imbalance+=std::abs(balance);
            heat[q]=ip*(1-v)+im*v+squared/(2*s);
            power+=heat[q];
        }
        result[0]=pos;
        result[1]=neg;
        result[2]=power;
        result[3]=imbalance;
        return iterations;
    } catch (...) { return -6; }
}
