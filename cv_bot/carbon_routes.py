"""Three-leg escape search in 320x200 world units. No future frames or desktop inputs."""
import math
import numpy as np

# 8 first moves, 5 second moves and 3 third moves. The second turn may
# bend around a pack. No branch can instantly double back. 50 ms samples.
def _paths():
    u = np.arange(8)*math.pi/4
    dirs = np.stack((np.cos(u),np.sin(u)),axis=1).astype(np.float32)
    first,second,third = np.indices((8,5,3)).reshape(3,-1)
    second=(first+second-2)%8
    third=(second+third-1)%8
    seq=np.column_stack((first,second,third))
    path=dirs[seq[:,np.repeat([0,1,2],[3,4,5])]].cumsum(axis=1)*.05
    return seq,path[:,:,0].copy(),path[:,:,1].copy()

_SEQ,_X,_Y=_paths()
_T = np.arange(1,13,dtype=np.float32)*.05
_WEIGHT = np.array([1.,1.,1.,.83,.76,.67,.59,.52,.46,.40,.34,.28],np.float32)

def choose(d, last, speed, limits, pursuers, base, totals, check_room=False):
    """Return initial heading and a compact explanation. Emergency vetoes
    refer to the first segment. Subsequent legs are replanned next frame."""
    px,py=d["player_grid"]
    x,y=round(px),round(py)
    enemy,bullet=d['enemy_edt'],d['bullet_edt']
    if not pursuers and enemy[y,x]>38 and bullet[y,x]>32:
        return base,None
    lag=min(.10,max(.0,d.get('input_lag',0.))+.016)
    lo,hi,top,bottom=limits
    sx,sy=last[0]*lag*speed,last[1]*lag*speed
    xx=np.clip(_X*speed+sx,lo,hi)
    yy=np.clip(_Y*speed+sy,top,bottom)
    ix=np.clip(np.rint(xx+px).astype(np.int32),0,319)
    iy=np.clip(np.rint(yy+py).astype(np.int32),0,199)
    e=enemy[iy,ix]
    b=bullet[iy,ix]
    # Ignore a distant moving bullet's old location in the later legs.
    # Red slashes stay solid. Protect the entire first stride in either case.
    if not d['slash_tele_count']:
        b[:,4:]+=12.
    # Positions of confirmed fast objects matter even if moving off the original ray.
    for obstacles,scale,target,pad in ((d['projs'],.5,b,4.),(d['chargers_g'],1.,e,11.5)):
        for x0,y0,vx,vy in obstacles:
            rx,ry=x0*scale-px,y0*scale-py
            if abs(rx)>105 or abs(ry)>105 or vx*vx+vy*vy<484:continue
            vx*=scale;vy*=scale
            t=min(.66,max(0.,-(rx*vx+ry*vy)/(vx*vx+vy*vy)))
            if (rx+vx*t)**2+(ry+vy*t)**2>72**2:continue
            delta_x=xx-(rx+vx*(_T+lag))
            delta_y=yy-(ry+vy*(_T+lag))
            dist=np.sqrt(delta_x*delta_x+delta_y*delta_y)-pad
            np.minimum(target,dist,out=target)

    for x_el, y_el, u_el, v_el in d.get('elites_g', ())[:2]:
        d_el = np.hypot(px + xx - x_el - u_el * (_T + lag), py + yy - y_el - v_el * (_T + lag)) - 12.0
        np.minimum(e, d_el, out=e)

    # Pursuers home towards the changing position, including during input delay.
    # Keep minimum gap per path, so a later escape never erases an earlier hit.
    if pursuers:
        pursuit=np.full_like(xx,128.)
        for rx,ry,v in pursuers:
            r=max(1.,math.hypot(rx,ry))
            qx,qy=rx*(1-v*lag/r),ry*(1-v*lag/r)
            for i in range(12):
                dx=qx-xx[:,i];dy=qy-yy[:,i]
                r=np.sqrt(dx*dx+dy*dy)
                step=.05*(v+(8 if i>=6 else 0))
                pursuit[:,i]=np.minimum(pursuit[:,i],r-step)
                f=step/np.maximum(r,step)
                qx=qx-dx*f;qy=qy-dy*f
        p=np.maximum(0.,(28.-pursuit)/14.)
    else:p=0.
    hit=np.maximum(0.,(13.-e)/7.)
    shot=np.maximum(0.,(11.-b)/6.)
    # Minimize worst exposure first, then cumulative exposure. A larger number
    # of distinct viable turns protects against one disappearing exit.
    risk=np.maximum(np.maximum(hit,shot),p)*_WEIGHT
    cost=risk.max(1)+risk.sum(1)*.055
    cost+=np.maximum(0.,(speed*.44-np.hypot(xx[:,-1],yy[:,-1]))/(speed*.44))*.32
    # Anti-Wall-Herding & Anti-45-Deg-Wall-Grind Law (Iter4_W11 t=709.5..712.9s Pursuer bottom-wall fix!):
    # 1) Never pick a first leg that clips against a nearby wall boundary (wasting 30%..100% of escape speed!).
    raw_x2, raw_y2 = _X[:, 2] * speed + sx, _Y[:, 2] * speed + sy
    clip_grind = np.abs(raw_x2 - xx[:, 2]) + np.abs(raw_y2 - yy[:, 2])
    cost += (clip_grind / np.maximum(1.0, speed * 0.15)) * 0.88
    # 2) Never flee Pursuers/packs/Elites radially INTO an outer arena wall or corner (including Leg 0 `xx[:, 2]`!) when lateral/interior room exists!
    wx_all = np.minimum(xx[:, 2:] - lo, hi - xx[:, 2:])
    wy_all = np.minimum(yy[:, 2:] - top, bottom - yy[:, 2:])
    wall_all_min = np.minimum(wx_all, wy_all).min(1)
    wall_now = min(-lo, hi, -top, bottom)
    wx0_r, wy0_r = min(-lo, hi), min(-top, bottom)
    leg0_wall_dive = ((wx0_r < 46.0) & (wx_all[:, 0] < wx0_r - 1.5)) | ((wy0_r < 42.0) & (wy_all[:, 0] < wy0_r - 1.5))
    approaching_wall = (wall_all_min < (wall_now - 1.5)) | leg0_wall_dive
    wall_pen = np.where(
        approaching_wall | (wall_all_min < 14.0),
        np.maximum(0.0, (40.0 - wall_all_min) / 40.0) * (0.72 if (pursuers or d.get('elites_g')) else 0.44),
        0.0,
    ) + np.where(leg0_wall_dive, 0.36, 0.0)
    corner_pen = (
        np.maximum(0.0, (58.0 - wx_all[:, -1]) / 58.0)
        * np.maximum(0.0, (50.0 - wy_all[:, -1]) / 50.0)
        * (0.95 if (pursuers or d.get('elites_g')) else 0.58)
    )
    cost += wall_pen + corner_pen
    # When approaching a dense pack OR pursued by fast Pursuers, count independent exits 0.6 to 1.0s
    # away. Paths clipped against the same edge cannot represent distinct exits.
    exits=None
    if check_room and (d['enemy_count']>=10 or bool(pursuers)) and not d['slash_tele_count']:
        ex = xx[:,-1] + .40 * speed * (_X[:,-1]-_X[:,-2])/.05
        ey = yy[:,-1] + .40 * speed * (_Y[:,-1]-_Y[:,-2])/.05
        tx=np.clip(np.rint(ex+px).astype(np.int32),0,319)
        ty=np.clip(np.rint(ey+py).astype(np.int32),0,199)
        free=(ex>=lo)&(ex<=hi)&(ey>=top)&(ey<=bottom)&(enemy[ty,tx]>=15)&(e[:,-3:].min(1)>=11)
        exits=((cost<.60)&free).reshape(8,5,3).any(2).sum(1)
        if exits.max()>=2:
            cost+=np.repeat(np.maximum(0.,2-exits)*.16,15)
    viable=(cost.reshape(8,5,3).min(2)<.60).sum(1)
    leg=cost.reshape(8,15).argmin(1)+np.arange(8)*15
    score=cost[leg]+.035*(5-viable)
    if score[base]<.525:
        return base,None
    # Never give up immediate bullet/charge clearance for a hypothetical opening.
    en=e[::15,:3].min(1)
    bu=b[::15,:3].min(1)
    safe=(bu>=max(5.,min(10.,bu[base])))&(en>=max(5.,min(9.,en[base])))
    safe&=np.hypot(xx[::15,2]-sx,yy[::15,2]-sy)>speed*.105
    safe&=totals>=totals[base]-42000.
    safe&=(viable>0)|(score[base]-score>.55)
    safe&=(bu>=min(14.,bu[base]))|(en>=en[base]+3.)
    # Do not initiate a U-turn when a usable non-reversing continuation remains (even with Pursuers, U-turning into 0 net velocity kills us!).
    if viable[base] or (pursuers and (viable[np.abs((np.arange(8)-base+4)%8-4) <= 2] > 0).any()):
        safe &= np.abs((np.arange(8)-base+4)%8-4) <= 2
    # Keep the old reflex score as a tie-break for pickups, elites, windups and walls.
    adjusted=score+np.maximum(0.,totals[base]-totals)/73000.
    adjusted[~safe]=np.inf
    k=int(adjusted.argmin())
    if k==base or adjusted[k]+.16>=score[base]:return base,None
    return k,dict(base=base,legs=_SEQ[leg[k]].tolist(),
                      risk=[round(float(score[j]),2) for j in (base,k)],
                      exits=[int(viable[j]) for j in (base,k)],
                      gaps=[[round(float(en[j]),1),round(float(bu[j]),1)] for j in (base,k)],
                      lag_ms=round(lag*1000),pursuit=bool(pursuers),
                      open_turns=None if exits is None else [int(exits[j]) for j in (base,k)])
