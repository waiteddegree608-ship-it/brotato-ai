from pathlib import Path
s=Path('try64.py').read_text('utf-8-sig').replace('night64','night69')
exec(s.split('s=edit')[0])
s=edit((r/'carbon_breakout.py').read_text('utf8'),'    if not lock and (max(wx, wy) > min(84.0, speed) or min(wx, wy) > 46 or d["enemy_count"] < 10):','''    # On an exposed flank, check for a clean tangential lane before being pinned.
    flank = max(wx, wy) > min(84.,speed)
    if flank and not lock:
        if min(wx,wy) > 60 or d["enemy_count"] < 14 or not (d["elites_g"] or d.get("slash_tele_count",0)):
            return None
        nx = (1 if px-x0 < x1-px else -1) if wx < wy else 0
        ny = (1 if py-y0 < y1-py else -1) if wy < wx else 0
        if nx*_D[base,0]+ny*_D[base,1] > .1:
            return None
        can_trade = False
    elif not lock and (min(wx, wy) > 46 or d["enemy_count"] < 10):''')
s=edit(s,'    if not lock:\n        owner._exit_goal','    if not lock and not flank:\n        owner._exit_goal')
s=edit(s,'    value[~safe]', '''    if flank and not lock:
        depth = nx*xx + ny*yy
        safe &= (depth[:,3] >= -3.) & (depth[:,-1] > 15.) & (area > 15.)
        safe &= (hazard[:,:8].min(1) >= 10.) & (exposed[:,:8].min(1) >= 13.)
    elif d.get("slash_tele_count",0) or d["elites_g"]:
        # A later turn cannot rescue a first step that backs into a vertex.
        outward = along[:,3] - max(min(-lo,hi),min(-top,bot))
        retreat = (outward < -3.) & (wall[:,3] < 18.)
        if outward[ref] >= 0 and min(en[ref],bu[ref]) >= 8.:
            safe &= ~retreat
    value[~safe]''')
exec("(r/'corner.py')"+Path('try64.py').read_text('utf-8-sig').replace('night64','night69').split("(r/'corner.py')")[1].split("run('corner'")[0])
run('turn',[(69,12,39,138),(69,12,23,185),(65,12,39,137),(58,12,26,116),(69,11,48,120),(68,11,32,124),(67,11,31,125)])
