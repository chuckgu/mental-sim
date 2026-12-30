// One overdamped tissue substep. Each spring and every pair contact contributes
// equal and opposite forces. Lengths are mm, time is seconds, coefficients synthetic.
#include <algorithm>
#include <cmath>
#include <vector>
struct Vec {
    double x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k)const{return {x*k,y*k,z*k};}
    double sq()const{return x*x+y*y+z*z;}
    double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
};
struct Prop {double drag,radius,contact,mobile,tag;};
struct Link {double rest,k,stiffening;};
struct Edge {int i,j;};
extern "C" int advance_rig(int n,int m,double dt,double radius,double power,double rinse,
   const Vec* origin,Vec* q,const Prop* prop,const Edge* edges,const Link* coeff,
   const unsigned char* active,double* memory,double* temp,double* dose,
   const Vec* tool,double* result,double shaft,const Vec* axis,double aspect,double reach){
    std::vector<Vec> f(n);
    std::vector<double> change(n);
    Vec arm{};
    double strain=0,thermal=0;
    const double relax=-std::expm1(-dt/.115);
    for(int e=0;e<m;e++){
        if(!active[e])continue;
        auto [i,j]=edges[e]; auto [L,k,h]=coeff[e];
        Vec d=q[j]-q[i]; double len=std::sqrt(d.sq()+1.e-16);
        double u=len-L, r=u/L;
        // SLS-like relaxing overstress in parallel with a stiffening elastic spring.
        double nonlinear=h*r*r/(.30+r*r);
        double tension=k*((1+nonlinear)*u+.75*(u-memory[e]));
        memory[e]+=relax*(u-memory[e]);
        Vec load=d*(tension/len);
        f[i]=f[i]+load; f[j]=f[j]-load;
        if(prop[i].tag==1)strain=std::max(strain,r);
        double flux=1.35*(temp[j]-temp[i]);
        change[i]+=flux;change[j]-=flux;
    }
    // Rebuild the broad phase in current coordinates. No rest-neighbour cutoff.
    // The fitted Studio patch also contains muscles above the outer cortex.
    constexpr int N=28, H=112;
    int head[N*N*H];
    std::fill_n(head,N*N*H,-1);
    std::vector<int> next(n);
    for(int i=0;i<n;i++){
        auto cell=[](double x){return int(std::floor(x/.68))+N/2;};
        int x=cell(q[i].x),y=cell(q[i].y),z=cell(q[i].z)+10;
        if(std::min({x,y,z})<1 || std::max(x,y)>=N-1 || z>=H-1)return -1;
        int id=x+N*y+N*N*z;
        for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){
            for(int j=head[id+a+b*N+c*N*N];j!=-1;j=next[j]){
                if(prop[i].tag==prop[j].tag)continue;
                Vec d=q[j]-q[i];double sep=prop[i].radius+prop[j].radius;
                if(d.sq()>=sep*sep)continue;
                double len=std::sqrt(d.sq()+1.e-16);
                Vec load=d*(.39*(sep-len)/len);
                f[i]=f[i]-load;f[j]=f[j]+load;
                double flux=.64*(temp[j]-temp[i]);
                change[i]+=flux;change[j]-=flux;
            }
        }
        next[i]=head[id];head[id]=i;
    }
    for(int i=0;i<n;i++){
        auto p=prop[i];Vec d=q[i]-*tool;
        double len=std::sqrt(d.sq()+1.e-16);
        double depth=std::max(0.,radius+p.radius-len);
        const double heat_d2=d.sq();
        // The narrow shaft can still displace a sheet as the rounded end passes.
        if(axis){
            // Radial penetration and gradient normal of a prolate ellipsoid.
            const double axial=d.dot(*axis);
            Vec side=d-*axis*axial;
            if(aspect!=1.){
                const double scaled=std::sqrt(side.sq()+axial*axial/(aspect*aspect)+1.e-16);
                depth=std::max(0.,radius*len/scaled+p.radius-len);
                d=side+*axis*(axial/(aspect*aspect));
                len=std::sqrt(d.sq()+1.e-16);
            }
            if(axial>0 && axial<=reach && shaft>0){
                const double radial=std::sqrt(side.sq()+1.e-16);
                if(shaft+p.radius-radial>depth){
                    depth=shaft+p.radius-radial; d=side; len=radial;
                }
            }
        }else if(d.z>0 && d.z<=37 && shaft>0){
            const double radial=std::sqrt(d.x*d.x+d.y*d.y+1.e-16);
            if(shaft+p.radius-radial>depth){
                depth=shaft+p.radius-radial; d.z=0; len=radial;
            }
        }
        double normal=p.contact*depth*(1+1.85*depth*depth);
        Vec load=d*(normal/len);
        f[i]=f[i]+load-(q[i]-origin[i])*p.drag;
        arm=arm-load;
        result[3+int(p.tag)]+=normal;
        q[i]=q[i]+f[i]*(dt*65*p.mobile);
        double source=power*std::exp(-.5*heat_d2/(.78*.78));
        double loss=(.92+rinse*2.75)*temp[i];
        change[i]+=source-loss;
        thermal+=(source-loss)*dt;
    }
    for(int i=0;i<n;i++){
        temp[i]+=dt*change[i];
        dose[i]+=dt*std::max(0.,temp[i]-.16);
        if(!(temp[i]>=0) || !(q[i].sq()<3600))return -2;
    }
    result[0]=arm.x;result[1]=arm.y;result[2]=arm.z;
    result[7]=strain;result[8]=thermal;
    return 0;
}

extern "C" int advance_l4(int n,int m,double dt,double radius,double power,double rinse,
   const Vec* origin,Vec* q,const Prop* prop,const Edge* edges,const Link* coeff,
   const unsigned char* active,double* memory,double* temp,double* dose,
   const Vec* tool,double* result,double shaft){
    return advance_rig(n,m,dt,radius,power,rinse,origin,q,prop,edges,coeff,
        active,memory,temp,dose,tool,result,shaft,nullptr,1.,37.);
}

// Preserve the original v0.13 ABI and contact dimensions.
extern "C" int advance(int n,int m,double dt,double radius,double power,double rinse,
   const Vec* origin,Vec* q,const Prop* prop,const Edge* edges,const Link* coeff,
   const unsigned char* active,double* memory,double* temp,double* dose,
   const Vec* tool,double* result){
    const int rc=advance_l4(n,m,dt,radius,power,rinse,origin,q,prop,edges,coeff,
        active,memory,temp,dose,tool,result,radius>.5 ? .46 : 0.);
    if(rc!=0)return rc;
    for(int i=0;i<n;i++)if(!(q[i].sq()<200))return -2;
    return 0;
}

// Check the nominal end of a 2 ms microstep. Restrict the search to each
// transverse slice of the tilted instrument. A fixed label blocks rotation too.
extern "C" int rig_blocked(const float* grid,int nx,int ny,int nz,
   const Vec* origin,double step,const Vec* tip,const Vec* axis,double radius,
   double axial,double shaft,double reach,int rotating){
    const Vec p=*tip-*origin, a=*axis;
    if(a.z<.9)return 1;
    const double span=std::max(axial,radius);
    const double wide=std::max(radius,shaft)/a.z;
    const int kmin=std::max(0,int(std::floor((p.z-span)/step)));
    const int kmax=std::min(nz-1,int(std::ceil((p.z+reach+shaft)/step)));
    for(int k=kmin;k<=kmax;k++){
        const double z=k*step-p.z, x=p.x+z*a.x/a.z, y=p.y+z*a.y/a.z;
        const int xmin=std::max(0,int(std::ceil((x-wide)/step)));
        const int ymin=std::max(0,int(std::ceil((y-wide)/step)));
        const int xmax=std::min(nx-1,int(std::floor((x+wide)/step)));
        const int ymax=std::min(ny-1,int(std::floor((y+wide)/step)));
        for(int i=xmin;i<=xmax;i++)for(int j=ymin;j<=ymax;j++){
            if(grid[(i*ny+j)*nz+k]<.5f)continue;
            const Vec d{i*step-p.x,j*step-p.y,z};
            const double along=d.dot(a), side=d.sq()-along*along;
            if(along>(rotating?axial:0.) && along<=reach && side<shaft*shaft)return 1;
            if(!rotating && side/(radius*radius)+along*along/(axial*axial)<1.)return 1;
        }
    }
    return 0;
}
