"""CPU kernels of the frozen controller, in execution order."""
from math import erf, erfc, exp, log, sqrt
import numpy as np
from numba import njit

@njit(cache=True)
def features(row):
    f,t,trend,i,rss,watts,scatter,w,h=row
    g=10*np.log10(1000*watts)-rss
    s=np.log(max(scatter,1.e-8))
    wide=max(w,25.)/50.
    return np.array([f,t,trend,i,rss,g,s,w,h,(t-25)/wide,(t-25)**2/wide**2,
        (i-32.)/wide,1-np.exp(-h/120),g+20*np.log10(f),s-rss*.1,
        (f-10)*(i-32)/16,trend/np.sqrt(h/60),1. if w==0 else 0.])


@njit(cache=True)
def forest_curve(row,offsets,children,split,threshold,intercept,coefficient,mu,sigma):
    x=(features(row)-mu)/sigma
    x=np.minimum(7.,np.maximum(-7.,x)).astype(np.float32)
    design=np.empty(len(x)+1,np.float32)
    design[0]=1.;design[1:]=x
    avg=np.zeros(16,np.float64)
    for root in offsets:
        node=root
        while split[node]>=0:
            node=children[node,0] if x[split[node]]<=threshold[node] else children[node,1]
        leaf=children[node,0]
        for a in range(16):
            val=intercept[leaf,a]
            if len(coefficient):
                for k in range(len(design)): val+=coefficient[leaf,k,a]*design[k]
            avg[a]+=val
    return avg/len(offsets)


@njit(cache=True)
def band_id(row):
    bw=int(row[7]);hold=int(row[8])
    w=0 if bw==0 else (1 if bw==50 else (2 if bw==75 else 3))
    h=0 if hold==60 else (1 if hold==120 else (2 if hold==300 else 3))
    return w*4+h


@njit(cache=True)
def pick(row,p,left,rem,table,w1,b1,w2,b2):
    n=left+1;r=rem-25*n
    if len(w1)==1:
        f,t,trend,i,rss,watts,scatter,w,h=row
        z=np.array([1.,(f-12)/4.,min(3.,max(-3.,(t-25)/8)),1. if w==50 else 0.,
                    min(3.,max(-1.,(np.log1p(np.ptp(p))-1.5)/1.5)),np.log(h/120.)/2,
                    (left-6)/9.,(r/n-11)/5.])
        mult=np.exp(w1[0]@z);l=b1@z;sq=b2[0]
    elif len(w1):
        f,t,trend,i,rss,watts,scatter,w,h=row
        z=np.array([(f-12)/4,(t-25)/6,(i-34)/6,np.log(h/120.),np.log(scatter/.18),rss+90,
            (10*np.log10(1000*watts)+17)/16,w==0,w==50,w==75,w==100,np.arcsinh(p[0]),np.arcsinh(p[5]),
            np.arcsinh(p[10]),np.arcsinh(p[15]),np.log1p(np.ptp(p)),np.argmin(p)/8.-1,(r/n-11)/7.,left/17.])
        z[:17]=np.minimum(8.,np.maximum(-8.,z[:17]))
        adj=np.tanh(w2@np.tanh(w1@z+b1)+b2)
        mult=np.exp(.8*adj[0]);l=.18*adj[1];sq=.035*adj[2]
    else: mult=1.;l=0.;sq=0.
    band=band_id(row);a0=max(0,r-15*left);a1=min(15,r)
    aout=a0;best=np.inf
    for a in range(a0,a1+1):
        cost=p[a]+mult*table[band,left,r-a]+l*(a-11)+sq*(a-11)**2
        if cost<best:best=cost;aout=a
    return aout+25


@njit(cache=True)
def interp(tab,temp,a):
    q=min(len(tab)-1.000001,max(0.,(temp-13)*4));idx=int(q);f=q-idx
    return (1-f)*tab[idx,a,0]+f*tab[idx+1,a,0],(1-f)*tab[idx,a,1]+f*tab[idx+1,a,1]


@njit(cache=True)
def design(row,grid,floor):
    rf,temp,tr,i,rss,watts,s,w,h=row; cur=int(i)-25
    wid=0 if w==0 else (1 if w==50 else (2 if w==75 else 3))
    lut=grid[wid,int(rf)-3];pn=max(1e-14,1e-3*10**(rss/10)-floor[wid,int(rf)-3]);lp=log(pn)
    prior=np.zeros(9);base=np.zeros(9);det=np.zeros(9);g0=np.zeros(9);power_res=0.
    for m in range(9):
        det[m]=(m//3-1)*.51;sl=(m%3-1)*.65
        base[m]=.103*(.78*7.5+.22*cur)+sl-10*tr
        g0[m],n=interp(lut,temp+base[m]+det[m],cur)
        r=(log(watts)-np.logaddexp(lp+g0[m],n))*10/log(10)
        prior[m]=exp(-.5*((sl/.65)**2+(det[m]/.51)**2+(r/1.7)**2))
        power_res+=prior[m]*r
    total=prior.sum();power_res/=max(1e-300,total)
    if total<1e-300:prior[:]=1/9.
    else:prior/=total
    raw=features(row);v=np.empty((16,len(raw)+11),np.float32);baseq=np.zeros(16)
    for a in range(16):
        qm=0.;smean=0.;gmean=0.;begin=0.;end=0.
        for step in range(3):
            decay=exp(-(step+.5)*h/(3*120));sn=0.
            for m in range(9):
                st=temp+det[m]+decay*base[m]+(1-decay)*.103*a
                g,n=interp(lut,st,a);ln=lp+g-n
                sn+=prior[m]*ln;gmean+=prior[m]*(g-g0[m])/3.
                qm+=prior[m]*erfc(sqrt(exp(min(12.,max(-20.,ln)))/2))/6.
            if step==0:begin=sn
            if step==2:end=sn
            smean+=sn/3.
        baseq[a]=qm
        v[a,:len(raw)]=raw
        v[a,len(raw):]=np.array([a/15.,(a-cur)/8.,(a-cur)*(-np.expm1(-h/120))/8.,(a-8)*(rf-13)/20.,
             smean,gmean,end-begin,log(.00005+qm),power_res,log(pn*1e12),smean*(rf-10)/10.])
    return v,baseq


@njit(cache=True)
def pred(row,grid,floor,roots,children,split,thr,val,base,mode):
    v,p=design(row,grid,floor);q=np.empty(16)
    for a in range(16):
        y=base
        for r in roots:
            j=r
            while split[j]>=0:
                j=children[j,0] if v[a,split[j]]<=thr[j] else children[j,1]
            y+=val[j]
        if mode==0: q[a]=np.expm1(min(7.,max(0.,y)))/4.
        elif mode==1:q[a]=np.expm1(min(7.,max(0.,y+np.log1p(400.*p[a]))))/4.
        else:q[a]=y
    return q-q[11]


@njit(cache=True)
def evaluate(features,roots,children,split,threshold,values,base):
    result=np.empty(len(features))
    for a in range(len(features)):
        q=base
        for r in roots:
            j=r
            while split[j]>=0:
                j=children[j,0] if features[a,split[j]]<=threshold[j] else children[j,1]
            q+=values[j]
        result[a]=q
    return result


@njit(cache=True)
def anchor_curve(row,grid,floor,measure,matched,tree,use_anchor):
    from_zero=row.copy();from_zero[8]=1.e-5
    start,_=design(from_zero,grid,floor)
    left=start[int(row[3])-25:int(row[3])-24].copy();left[0,16]=row[2]
    initial=left[0,22]
    sn0=evaluate(left,*measure)[0]+initial;sn1=evaluate(left,*matched)[0]+initial
    z,p=design(row,grid,floor)
    inputs=np.empty((16,z.shape[1]+6),np.float32);inputs[:,:z.shape[1]]=z
    for a in range(16):
        rel=z[a,22]-initial;s0=sn0+rel;s1=sn1+rel;sl=z[a,24]*.5
        prob=0.
        for s in (s1-sl,s1,s1+sl):
            prob+=erfc(np.sqrt(np.exp(min(10.,max(-15.,s)))/2))/6
        inputs[a,-6:]=np.array([s0,s1,rel,s0-sl,s0+sl,np.log1p(400*prob)])
        if use_anchor:p[a]=prob
    out=evaluate(inputs,*tree)
    for a in range(16):out[a]=np.expm1(min(7.,max(0.,out[a]+np.log1p(400*p[a]))))/4.
    return out-out[11]


@njit(cache=True)
def allocate(row,p,left,rem,table,coef,quad):
    f,t,tr,i,rss,watts,scatter,w,h=row
    ctx=np.array([(f-12)/4.,(t-25)/6.,(i-34)/6.,np.log(h/120.),np.log(scatter/.18),rss+90.,
           (10*np.log10(1000*watts)+17)/16.,w==0,w==50,w==75,w==100,np.arcsinh(p[0]),np.arcsinh(p[5]),
           np.arcsinh(p[10]),np.arcsinh(p[15]),np.log1p(np.ptp(p)),np.argmin(p)/8.-1])
    ctx=np.minimum(2.,np.maximum(-2.,ctx/2))
    n=left+1;r=rem-25*n;u=(r/n-11)/7.;l=left/17.
    z=np.empty(coef.shape[0]);z[0]=1.;z[1:18]=ctx;z[18]=u;z[19]=l
    if quad:
        z[20:37]=ctx*u
        for j,k in enumerate((0,1,4,11,14,15)):z[37+j]=l*ctx[k]
        z[43]=u*u;z[44]=l*u;z[45]=ctx[0]*ctx[4];z[46]=ctx[0]*ctx[15];z[47]=ctx[1]*ctx[8];z[48]=ctx[4]*ctx[15]
    adj=np.minimum(1.5,np.maximum(-1.5,z@coef))
    low=max(0,r-15*left);hi=min(15,r);band=band_id(row);best=1.e99;aout=low
    for a in range(low,hi+1):
        val=p[a]+(1+.55*adj[0])*table[band,left,r-a]+.16*adj[1]*(a-11)+.03*adj[2]*(a-11)**2
        if val<best:best=val;aout=a
    return aout+25
