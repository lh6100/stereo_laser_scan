"""Sample the raw Mono8 stripe after capture. Never control light or motion."""
from pathlib import Path
import math
import cv2
import numpy as np


def stripe_columns(raw, dark):
    # Physical sensor Y is the stripe profile axis on the rotated V2 pair.
    src=np.ascontiguousarray(raw[:,::4])
    if dark is not None:
        signal=cv2.subtract(src,np.ascontiguousarray(dark[:,::4]))
    else:
        floor=np.median(src[::8],axis=0).astype(np.uint8)
        signal=cv2.subtract(src,np.broadcast_to(floor,src.shape))
    smooth=cv2.GaussianBlur(signal,(1,5),0)
    y=np.argmax(smooth,axis=0)
    x=np.arange(len(y))
    good=(y>=3)&(y<src.shape[0]-3)&(smooth[y,x]>=18)
    x,y=x[good],y[good]
    # Require support on both sides of the peak, excluding isolated hot pixels.
    ok=(signal[y-1,x]>=6)&(signal[y+1,x]>=6)
    x,y=x[ok],y[ok]
    yy=y[None,:]+np.arange(-2,3)[:,None]
    return np.stack([src[yy,x].max(0),signal[yy,x].max(0)],axis=1),src.shape[1]


def measure(root,records,bank=None,dynamic=True,dark=True):
    root=Path(root)
    groups={}
    for i,r in enumerate(records):
        groups.setdefault(int(r.get("roi_stage",0)),[]).append(i)
    result={}
    for k,side in enumerate(("left","right")):
        all_samples=[]
        total=0
        by_stage=[]
        for stage,ids in sorted(groups.items()):
            bg=None
            if dark:
                key=f"background_{stage}_{side}.png" if dynamic else f"background_{side}.png"
                if not dynamic and bank is not None:
                    bg=bank[-1,k]
                else:
                    bg=cv2.imread(str(root/key),0)
                    if bg is None: raise ValueError("缺少关光参考图")
            samples=[]
            cols=0
            n=min(len(ids),8 if dynamic else 24)
            for j in range(n):
                i=ids[int((j+.5)*len(ids)/n)]
                a=bank[i,k] if bank is not None else cv2.imread(str(root/side/f"{i+1:04d}.png"),0)
                if a is None: raise ValueError("缺少原图")
                peaks,width=stripe_columns(a,bg)
                samples.append(peaks)
                cols+=width
            block=np.concatenate(samples)
            total+=cols
            all_samples.append(block)
            by_stage.append(dict(stage=stage,**summarize(block,cols)))
        result[side]=dict(stages=by_stage,**summarize(np.concatenate(all_samples),total))
    return result


def summarize(a,cols):
    if not len(a):return dict(count=0,coverage=0.)
    raw,signal=a.T
    return dict(count=len(a),coverage=len(a)/cols,clipped=float(np.mean(raw==255)),
                peak=[float(x) for x in np.percentile(raw,[10,50,85,95])],
                contrast10=float(np.percentile(signal,10)),weak=float(np.mean(signal<40)))


def recommend(stats,us,gain,goal="balanced",max_us=9000):
    """One conservative step. Raw clipping is censored, so always re-meter."""
    a,b=stats["left"],stats["right"]
    if goal not in ("balanced","highlights"):
        raise ValueError("invalid exposure goal")
    if min(a["count"],b["count"])<128 or min(a["coverage"],b["coverage"])<.04:
        return dict(reason="insufficient",usable=False)
    if min(a["coverage"],b["coverage"])<.45*max(a["coverage"],b["coverage"]):
        return dict(reason="imbalance",usable=False)
    mid=min(a["peak"][1],b["peak"][1])
    bright=max(a["clipped"],b["clipped"])
    weak=max(a["weak"],b["weak"])
    if max(a["peak"][1],b["peak"][1])>2.5*max(mid,1):
        return dict(reason="imbalance",usable=False)
    target=155 if goal=="balanced" else 120
    ratio=1.
    reason="hold"
    if weak>.2 and bright>.18:
        reason="mixed"
    elif bright>.55 and mid>=235:
        ratio=.375 if goal=="balanced" else .30
        reason="clipped"
    elif mid<target*.88 or weak>.18:
        ratio=min(1.65,max(1.15,target/max(mid,1)))
        if bright>.25:ratio=min(ratio,1.25)
        reason="dim"
    elif mid>target*1.12 and (bright>.03 or mid>=215):
        ratio=max(.5,target/mid)
        reason="bright"
    elif bright>.12 and weak>.09:
        reason="mixed"
    # Prefer photons over gain. Do not trade exposure against noise when holding.
    new_us,new_gain=us,gain
    if ratio!=1:
        effective=us*10**(gain/20)*ratio
        new_us=min(max_us,max(100,100*round(effective/100)))
        new_gain=0.
        if effective>max_us:
            required=20*math.log10(effective/max_us)
            limit=min(6.,gain+2.) if ratio>1 else gain
            new_gain=max(0.,min(limit,round(required*2)/2))
            if ratio>1 and gain>6:
                new_us,new_gain=us,gain
        if (new_us,new_gain)==(us,gain):
            reason="limit"
    return dict(usable=True,reason=reason,exposure_us=int(new_us),gain_db=float(round(new_gain,2)),
                change=(new_us,new_gain)!=(us,gain))


def advice(root,manifest,mode,bank=None,dark=True):
    cam=manifest["camera_config"]
    us=int(cam["exposure_us"])
    gain=float(cam["gain_db"])
    dynamic=bool(manifest.get("dynamic_roi"))
    cap=9000 if dynamic else 10000
    if not mode or us<45 or us>cap or not 0<=gain<=24:
        raise ValueError("曝光参数超出扫描范围")
    stats=measure(root,manifest["records"],bank,dynamic,dark)
    result=dict(version=1,mode=mode,exposure_us=us,gain_db=gain,eyes=stats,dark_reference=dark)
    for goal in ("balanced","highlights"):
        result[goal]=recommend(stats,us,gain,goal,cap)
    return result
