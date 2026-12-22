from audit48 import ROOT
s=(ROOT/'runner.py').read_text('utf8')
s=s.replace('    trail = deque(maxlen=100)','    trail = deque(maxlen=260)\n    route_changes = 0')
s=s.replace('                if threats:\n                    pursuit_frames', '''                route = getattr(planner, "route_decision", None)
                if route:
                    route_changes += 1
                    log(dict(event="route_change", wave=wave_est, t=round(now-t_start,3), **route))
                if threats:
                    pursuit_frames''')
s=s.replace('''                              [[round(v,1) for v in row] for row in threats]])''','''                              [[round(v,1) for v in row] for row in threats],
                              [int(percept["enemy_count"]),len(percept["projs"]),
                               round(float(percept["enemy_edt"][round(gy),round(gx)]),1),
                               round(float(percept["bullet_edt"][round(gy),round(gx)]),1)],
                              route])
                while trail and trail[0][0] < now-t_start-4.25:
                    trail.popleft()''')
s=s.replace('''                         pursuit_frames=pursuit_frames, pursuit_cuts=pursuit_cuts,''','''                         pursuit_frames=pursuit_frames, pursuit_cuts=pursuit_cuts,
                         route_changes=route_changes,''')
s=s.replace('                pursuit_frames = pursuit_cuts = 0','                route_changes = pursuit_frames = pursuit_cuts = 0')
s=s.replace('''                if action == "go":
                    if stop_at_shop''','''                note = getattr(shop_brain, "shop_budget_note", "")
                if note and action in ("go", "reroll"):
                    desc += " [" + note + "]"
                if action == "go":
                    if stop_at_shop''')
(ROOT/'runner_trial.py').write_text(s,'utf8')
