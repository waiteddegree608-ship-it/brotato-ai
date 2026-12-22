"""Evidence for a finished run. Opening cash and the first post-wave HUD are separate."""
from opening51 import *
def capture(n,times,shape):
    js,path=read(n)
    assert js[-1]['event']=='end'
    c=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    v=CarbonVision()
    fs=[]
    for t in times:
        c.set(0,1000*t);ok,f=c.read();assert ok
        v.set_last_command(0.,0.)
        if shape is None:
            fs.append(f[:215,:224].copy())
        else:fs.append(cv2.resize(f,shape,interpolation=cv2.INTER_AREA))
    c.release()
    return np.hstack(fs)
def money(n):
    js,_=read(n)
    ts=[next(e['t'] for e in js if e.get('wave')==i and e['event'] in ('upgrade','shop')) for i in range(1,4)]
    return capture(n,ts,None)
if __name__=='__main__':
    dest=Path("takeover_backup/night52")
    cv2.imwrite(str(dest/'early.png'),np.vstack([money(n) for n in [46,48,50,51,52]]))
    cv2.imwrite(str(dest/'cross.png'),np.vstack([capture(n,times,(366,229)) for n,times in
        [(52,[472.81,473.10,474.52,474.77]),(52,[607.19,607.44,607.61,607.71]),
         (52,[609.52,609.75,609.96,610.09]),(46,[591.,591.3,591.6,592.0])]]))
