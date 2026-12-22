import cv2
from pathlib import Path
b=Path('takeover_backup/night34')
tpl=cv2.resize(cv2.imread('732.7.png',0),(320,200),interpolation=3)[122:134,282:296]
h=(b/'helper.txt').read_text('utf-8-sig').replace('DESCRIPTOR',tpl.tobytes().hex())
s=(b/'carbon_planner.py').read_text('utf8').replace('class CarbonPlanner:',h+'\nclass CarbonPlanner:')
s=s.replace('        for idx, dx, dy, _name in candidates:', '''        self.pursuers = _pursuers(self, percept, t_now)
        rerank = []
        lookahead = (self.pursuers and not (in_iframes or slash_active or windups)
                     and ed0 >= 10 and bd0 >= 12
                     and sum(math.hypot(x*.5-pgx,y*.5-pgy) < 70
                             for x,y,*_ in percept.get("projs",())) < 5)
        limits = clamp_x1-pgx,clamp_x2-pgx,clamp_y1-pgy,clamp_y2-pgy
        for idx, dx, dy, _name in candidates:''').replace('            if total > best_total:', '''            if lookahead:
                danger = _pursuit_cost(self.pursuers,dx*speed_g,dy*speed_g,min(.075,max(0.,percept.get("input_lag",0.))),limits)
                safe = (idx != -1 and not (crossed_live_enemy or crossed_live_hazard)
                        and min(enemy_edt[mid_y,mid_x],enemy_edt[end_y,end_x]) >= 10
                        and min(bullet_edt[mid_y,mid_x],bullet_edt[end_y,end_x]) >= 12
                        and not (moving_projs_g and hit_spacetime) and not (chargers_g and hit_chg)
                        and wall_pin_pen >= 0 and reflex_score > -8500)
                rerank.append((total,danger,safe,(dx,dy)))
            if total > best_total:''').replace('        self._last_dir = best_dir','''        if rerank:
            base = max(rerank,key=lambda a:a[0])[1]
            if base >= .35:
                value = best_total
                for score,danger,safe,direction in rerank:
                    adjusted = score + 36000*(base-danger)
                    if safe and danger <= base-.20 and adjusted > value:
                        value,best_dir,best_reason = adjusted,direction,"evade_pursuer"
        self._last_dir = best_dir''')
(b/'candidate.py').write_text(s,'utf8')
v=(b/'carbon_vision.py').read_text('utf8').replace('            "player_grid": (px','            "_pur_view": (gray, cam_dx_pre, cam_dy_pre),\n            "player_grid": (px')
(b/'vision.py').write_text(v,'utf8')




