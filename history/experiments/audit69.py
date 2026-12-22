from pathlib import Path
s=Path('try64.py').read_text('utf-8-sig').replace('night64','night69')
exec(s.split('s=edit')[0])
s=edit((r/'carbon_breakout.py').read_text('utf8'),'        base=base,','''        base=base,
        # E, SE, S, SW, W, NW, N, NE. Gap through 0.24s and number
        # of viable suffixes. Hazard includes shots and area telegraphs.
        options=dict(enemy=exposed[::15,:4].min(1).clip(-99,99).astype(int).tolist(),
                     bullet=b[::15,:4].min(1).clip(-99,99).astype(int).tolist(),
                     aoe=d["aoe_edt"][iy[::15,:4],ix[::15,:4]].min(1).clip(-99,99).astype(int).tolist(),
                     viable=safe.reshape(8,15).sum(1).tolist(),
                     previous=[round(float(x),2) for x in last[:2]]),''')
exec("(r/'corner.py')"+Path('try64.py').read_text('utf-8-sig').replace('night64','night69').split("(r/'corner.py')")[1].split("run('corner'")[0])
run('audit',[(69,12,25,54),(64,11,33,44)])

