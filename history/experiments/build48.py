from audit48 import ROOT
s=(ROOT/'carbon_planner.py').read_text('utf8')
s=s.replace('import cv2','import cv2\nfrom takeover_backup.night47 import routes')
s=s.replace('        rerank = []','''        self.route_decision = None
        totals = np.empty(8)
        rerank = []''')
s=s.replace('            if total > best_total:', '''            if idx != -1:
                totals[idx] = total
            if total > best_total:''')
s=s.replace('        self._last_dir = best_dir','''        if (self._wave >= 7 and best_dir != (0.,0.) and not in_iframes
                and not ring_cage and not windups and best_reason != 'evade_pursuer'):
            base = int(round(math.atan2(best_dir[1], best_dir[0])*4/math.pi)) % 8
            k, self.route_decision = routes.choose(percept, self._last_dir, speed_g, limits,
                                                   self.pursuers, base, totals)
            if k != base:
                best_dir = _DIRS_8[k][:2]
                best_reason = "evade_pursuer" if self.pursuers else "escape_route"
        self._last_dir = best_dir''')
(ROOT/'planner.py').write_text(s,'utf8')
