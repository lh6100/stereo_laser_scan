#pragma once
// Included inside reconstruct_native.cpp's anonymous namespace.
// Index original sensor samples before background subtraction, rectification and blur.
struct SensorWindow {
    const uint8_t* data=nullptr;
    const int16_t* xy=nullptr;
    const uint16_t* frac=nullptr;
    int width=0,height=0,stride=0;
    int sample(int i) const {
        if(!data)return -1;
        int x=xy[2*i]+((frac[i]&31)>=16);
        int y=xy[2*i+1]+(((frac[i]>>5)&31)>=16);
        if(unsigned(x)>=unsigned(width)||unsigned(y)>=unsigned(height))return -1;
        return data[size_t(y)*stride+x];
    }
};

struct Window {
    float bg,floor;
    int radius;
};

inline Window adaptive_window(const float* v,const uint8_t* mask,int w,int p,int r,float bg){
    // Estimate local pedestal and noise on the less contaminated flank.
    float level=1e9f,noise=1;
    for(int sign:{-1,1}){
        float sum=0,sq=0;
        int n=0;
        for(int k=r+2;k<=2*r+4;k++){
            int i=p+sign*k;
            if(unsigned(i)>=unsigned(w)||!mask[i])continue;
            sum+=v[i];sq+=v[i]*v[i];++n;
        }
        if(n>=4 && sum/n<level){
            level=sum/n;
            noise=std::sqrt(std::max(1.f,sq/n-level*level));
        }
    }
    float pk=v[p];
    if(level<1e9f)bg=std::clamp(level,bg,bg+.35f*(pk-bg));
    const float amplitude=pk-bg;
    float cut=bg+std::clamp(2.5f*noise,.10f*amplitude,.45f*amplitude);
    int span=1;
    for(int s:{-1,1}){
        for(int k=1;k<=r;k++){
            int i=p+k*s;
            if(unsigned(i)>=unsigned(w)||!mask[i]||v[i]<bg+.5f*amplitude)break;
            ++span;
        }
    }
    // Bound the fitted region by the candidate suppression neighbourhood.
    return {bg,cut,std::clamp(int(std::ceil(1.15f*span)),std::min(3,r),std::max(1,2*r-1))};
}

// Weighted least squares for log(I-background)=a+b*t+c*t^2, centered on the peak.
inline bool gaussian_center(const float* v,const uint8_t* mask,int p,int lo,int hi,
                            const Window& win,float& center){
    double s0=0,s1=0,s2=0,s3=0,s4=0,b0=0,b1=0,b2=0;
    int l=0,r=0;
    for(int i=lo;i<hi;i++){
        if(!mask[i]||v[i]<=win.floor)continue;
        double t=i-p,d=v[i]-win.bg,w=d*d,b=w*std::log(d);
        s0+=w;s1+=w*t;s2+=w*t*t;s3+=w*t*t*t;s4+=w*t*t*t*t;
        b0+=b;b1+=b*t;b2+=b*t*t;
        l+=i<p;r+=i>p;
    }
    if(l<2||r<2||s0<=0)return false;
    double u=s2-s1*s1/s0,v12=s3-s1*s2/s0,z=s4-s2*s2/s0;
    double det=u*z-v12*v12;
    if(det<1e-8*u*z||det<=0)return false;
    double b=(b1-s1*b0/s0),c=(b2-s2*b0/s0);
    double lin=(b*z-c*v12)/det,quad=(c*u-b*v12)/det;
    if(!(quad<-.003 && quad>-2.))return false;
    double x=p-.5*lin/quad;
    if(!std::isfinite(x)||std::abs(x-center)>1.25||x<lo||x>hi-1)return false;
    center=float(x);
    return true;
}

// Principal structure-tensor eigenvector gives the normal in the rectified image.
// Convert its displacement back to the intersection with the original epipolar row.
inline bool normal_center(const uint8_t* im,const uint8_t* mask,int w,int h,int y,int p,
                          const Window& win,float& center){
    int r=std::min(win.radius,4);
    if(y<3||y>=h-3||p<=r||p>=w-r-1)return false;
    float xx=0,xy=0,yy=0;
    for(int v=y-2;v<=y+2;++v)for(int u=p-r;u<=p+r;++u){
        int i=v*w+u;
        if(!(mask[i-1]&&mask[i+1]&&mask[i-w]&&mask[i+w]))return false;
        float dx=im[i+1]-im[i-1],dy=im[i+w]-im[i-w];
        xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;
    }
    float gap=std::hypot(xx-yy,2*xy);
    if(xx+yy<100||gap<.35f*(xx+yy))return false;
    float angle=.5f*std::atan2(2*xy,xx-yy);
    float nx=std::cos(angle),ny=std::sin(angle);
    if(nx<.55f)return false;
    float mass=0,moment=0;
    int kmax=std::max(3,int(std::ceil(win.radius*nx)));
    // Short, symmetric tangent averaging suppresses speckle. Reject profiles
    // near discontinuities instead of averaging across an occlusion.
    float prev=0,mid=0;
    for(int k=-kmax-1;k<=kmax+1;k++){
        float value=0;
        for(int t=-1;t<=1;t++){
            float u=center+k*nx-t*ny,v=y+k*ny+t*nx;
            if(u<0||v<0||u>=w-1||v>=h-1)return false;
            int i=int(v)*w+int(u);
            if(!(mask[i]&&mask[i+1]&&mask[i+w]&&mask[i+w+1]))return false;
            float a=u-int(u),b=v-int(v);
            float sample=(1-b)*((1-a)*im[i]+a*im[i+1])+b*((1-a)*im[i+w]+a*im[i+w+1]);
            if(k==0&&sample<win.floor)return false;
            value+=sample*(t==0?.5f:.25f);
        }
        if(k>=-kmax+1){
            float d=std::max(0.f,.25f*(prev+2*mid+value)-win.floor);
            mass+=d*d;moment+=(k-1)*d*d;
        }
        prev=mid;mid=value;
    }
    if(mass<=1e-6f)return false;
    float correction=moment/(mass*nx);
    if(!std::isfinite(correction)||std::abs(correction)>1.25f)return false;
    center+=correction;
    return true;
}
