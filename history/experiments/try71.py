from pathlib import Path
s=Path('try64.py').read_text('utf-8-sig').replace('night64','night71')
exec(s.split('s=edit')[0])
s=edit((r/'carbon_breakout.py').read_text('utf8'),'    alt = int(_a[k])','''    # Resist an about-face back into the corner only when a safe
    # continuation clears the same immediate threats without trading HP.
    if lock and owner._wave == 11:
        align = _D[_a,0]*last[0]+_D[_a,1]*last[1]
        room = along[:,3] - max(min(-lo,hi),min(-top,bot))
        if align[k] < -.5:
            clean = safe & (align >= .7) & (progress[:,3] >= speed*.19) & ~touch.any(1)
            clean &= hazard[:,:8].min(1) >= 12.
            clean &= exposed[:,:8].min(1) >= 12.
            m = int(np.where(clean,value,-np.inf).argmax())
            if clean[m] and value[m] >= value[k]-10.:
                k = m
    alt = int(_a[k])''')
exec("(r/'corner.py')"+Path('try64.py').read_text('utf-8-sig').replace('night64','night71').split("(r/'corner.py')")[1].split("run('corner'")[0])
run('steady',[(71,11,40,185),(70,11,39,130),(64,11,33,184),(63,11,37,168),(65,11,38,140),(69,11,48,120),(68,11,32,124)])
