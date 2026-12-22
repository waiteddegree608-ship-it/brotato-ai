from pack56 import root,edit
def src(name):return (root/f'carbon_{name}.py').read_text('utf8')
def save(name,s):
 compile(s,name,'exec')
 (root/f'mix_{name}.py').write_text(s,'utf8')
p=src('planner')
p=edit(p,'self._wave > 3 or ed0 < 24 or bd0 < 30','self._wave > 10 or ed0 < 20 or bd0 < 22')
p=edit(p,'or windups or percept["projs"]):','or windups or self.pursuers or self.breakout_decision):')
p=edit(p,'if (self._wave <= 3 and self._collect_clear_since','if (self._wave <= 10 and self._collect_clear_since')
p=edit(p,'t_now - self._collect_clear_since >= .14','t_now - self._collect_clear_since >= .10')
p=edit(p,'        self.collect_decision = None\n        # One clear','''        # Approach the firing perimeter, never the egg itself. Auto-aim
        # chooses the actual target. Maintain clearance from nearby enemies.
        if (7 <= self._wave and eggs_g and hp_ratio >= .60 and not self.pursuers
                and not (in_iframes or ring_cage or slash_active or chargers_g or windups
                         or elites_g or self.route_decision or self.breakout_decision)
                and best_reason in ("orbit","pickup_gold") and ed0 >= 23 and bd0 >= 24):
            k = carbon_collect.egg_lane(percept, speed_g, limits, totals, best_dir, self._last_dir)
            if k is not None:
                best_dir = _DIRS_8[k][:2]
                best_reason = "egg_lane"
        self.collect_decision = None
        # One clear''')
save('planner',p)
c=src('collect').replace('wave <= 3 or d["hp_ratio"] < 0.85','wave <= 10 or d["hp_ratio"] < (0.70 if wave <= 6 else 0.82)').replace('or len(d["projs"])','or len(d["projs"]) > 8').replace('d["enemy_count"] > 9','d["enemy_count"] > 24').replace('min_enemy = 24','min_enemy = 20').replace('bullet[iy, ix] < 30','bullet[iy, ix] < 22').replace('room >= 20','room >= 16').replace('min(30.0, room[base]) - 4.0','min(24.0, room[base]) - 5.0').replace('extra >= 0.46','extra >= 0.36').replace('8200.0','11500.0')
c=edit(c,'    value = totals +','''    # Ignore distant bullets only if their swept path also misses us.
    for bx, by, vx, vy in d["projs"]:
        rx, ry = bx*.5-x, by*.5-y
        for start, duration, ux, uy, ax, ay in (
            (0.,lag,last[0],last[1],0.,0.), (lag,.48,_U,_V,sx,sy)):
            a, b = rx+vx*.5*start-ax, ry+vy*.5*start-ay
            u, v = vx*.5-ux*speed, vy*.5-uy*speed
            t = np.clip(-(a*u+b*v)/(u*u+v*v+1e-6),0.,duration)
            valid &= (a+t*u)**2+(b+t*v)**2 >= 17**2
    if not valid.any():
        return None
    value = totals +''')
c+="""

def egg_lane(d, speed, limits, totals, best, last):
    if d["projs"] or d.get("aoe_rings_g") or best == (0., 0.):
        return None
    x,y = d["player_grid"]
    ex,ey = min(d["eggs_g"],key=lambda z: math.hypot(z[0]-x,z[1]-y))
    dist = math.hypot(ex-x,ey-y)
    if not 44 < dist < 94:
        return None
    base = round(math.atan2(best[1],best[0])*4/math.pi)%8
    lag = min(.10,d.get("input_lag",0.)+.016)
    xx,yy = _DX[:,:6]*speed+last[0]*speed*lag,_DY[:,:6]*speed+last[1]*speed*lag
    lo,hi,top,bot = limits
    ok = ((xx>=lo+10)&(xx<=hi-10)&(yy>=top+10)&(yy<=bot-10)).all(1)
    X,Y = np.clip(np.rint(xx+x).astype(int),0,319),np.clip(np.rint(yy+y).astype(int),0,199)
    for field, gap in (("enemy_edt",18),("bullet_edt",18),("spawn_edt",16),("aoe_edt",15)):
        if d.get(field) is not None:
            ok &= d[field][Y,X].min(1)>=gap
    end = np.hypot(xx[:,-1]+x-ex,yy[:,-1]+y-ey)
    gain = abs(end[base]-38)-np.abs(end-38)
    ok &= (end>=31)&(end<dist)&(gain>5)&(_U*last[0]+_V*last[1]>=-.01)
    ok &= totals>=totals[base]-10500
    if not ok.any():return None
    return int(np.argmax(np.where(ok,totals+gain*700.,-np.inf)))
"""
c=c.replace('not d["coins"]','not (d["coins"] or d.get("fruits"))').replace('in d["coins"]:','in d["coins"] + d.get("fruits", []):')
save('collect',c)
s=src('shop')
s=edit(s,'target = 8 if wave <= 6 else (12 if wave <= 10 else 16)','''# Pay for mobility before pursuit waves, taper once the build
                # has room to kite. Keep early damage and armor competitive.
                target = 8 if wave <= 3 else (14 if wave <= 6 else (18 if wave <= 10 else 20))''')
s=edit(s,'16. * need + 9. * extra + 4. * (val - need - extra)','(19. if wave >= 4 else 16.) * need + 7. * extra + 2. * (val - need - extra)')
s=edit(s,'("速度" in t and spd_def_now)','("速度" in t.replace("攻击速度", "") and spd_def_now)')
save('shop',s)
(root/'mixed.py').write_text(p.replace('from cv_bot import carbon_collect, carbon_breakout','from cv_bot import carbon_breakout\nfrom takeover_backup.night56 import mix_collect as carbon_collect'),'utf8')
a=open('test_collect51.py',encoding='utf-8-sig').read().replace('night51.carbon_planner','night56.carbon_planner').replace('night51.trial','night56.mixed').replace('night51 import carbon_collect','night56 import mix_collect').replace('backup/night51','backup/night56')
a=a.split("if __name__")[0]+"""if __name__=='__main__':
 run('release',[(n,w,t,68) for n,w,t in [(56,4,19),(56,5,23),(56,6,27),(48,6,35),(1,4,21),(1,7,23),(55,5,25),(52,6,21),(54,10,37),(50,9,31),(51,3,22),(53,2,16),(56,11,22),(54,11,28),(1,11,35),(51,11,30)]])
"""
open('testmix56.py','w',encoding='utf8').write(a)
r=(root/'runner.py').read_text('utf8')
r=r.replace('collect_frames = collect_turns = 0','collect_frames = collect_turns = egg_frames = egg_approach = 0')
r=edit(r,'                collect = getattr','''                if percept.get("eggs_g"):
                    egg_frames += 1
                    if reason == "egg_lane":
                        egg_approach += 1
                        if egg_approach == 1 or egg_approach % 12 == 0:
                            log(dict(event="egg_lane",wave=wave_est,t=round(now-t_start,3),
                                     player=percept["player_grid"],targets=percept["eggs_g"],move=[dx,dy]))
                collect = getattr''')
r=edit(r,'coast_frames=coast_frames,','coast_frames=coast_frames, egg_frames=egg_frames, egg_approach=egg_approach,')
(root/'mix_runner.py').write_text(r,'utf8')
