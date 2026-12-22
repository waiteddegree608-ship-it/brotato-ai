from pathlib import Path
r=Path('cv_bot/carbon_vision.py')
s=Path('takeover_backup/v3/carbon_vision.py').read_text('utf8')
s=s.replace('        self._last_t = 0.0','        self._last_t = 0.0\n        self._brute_tracks = []')
a=s.index('        if best_pt is not None:\n            alpha')
s=s[:a]+'''        # A short red bar above a dark hat can touch the weapon sprite.
        # Extract horizontal runs instead of requiring an isolated contour.
        if .05 <= hud_hp_ratio <= .36 and not best_has_hp:
            lx, ly = max(12, int(pred_x)-108), max(54, int(pred_y)-110)
            rx, ry = min(630, int(pred_x)+108), min(382, int(pred_y)+90)
            strip = cv2.inRange(hsv[ly:ry,lx:rx], (0,0,17), (180,45,82))
            strip = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((2,10),np.uint8), anchor=(5,1))
            for contour in cv2.findContours(strip,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                tx, ty, tw, th = cv2.boundingRect(contour)
                if not (11 <= tw <= 22 and 2 <= th <= 5):
                    continue
                xx, yy = lx+tx-1, ly+ty-1
                cx, cy = xx+tw-10., yy+th*.5+16.
                if not (bounds[0]+8 < cx < bounds[2]-8 and bounds[1]+8 < cy < bounds[3]-8):
                    continue
                if min(np.count_nonzero(hsv[row,xx:xx+tw,2] < 39) for row in (yy-1,yy+th)) < tw*.65:
                    continue
                if cv2.countNonZero(red_raw[yy:yy+th,xx-8:xx]) < 2:
                    continue
                sectors = _count_weapon_ring_sectors(cx,cy)
                if sectors >= 3 and not _is_tree_sprite(cx,cy):
                    rank = 390 + 28*sectors - math.hypot(cx-pred_x,cy-pred_y)
                    if rank > best_score:
                        best_score, best_pt, best_has_hp = rank, (cx,cy), True

'''+s[a:]
s=s.replace('        for cc in cv2.findContours(crimson_closed','        brute_candidates = []\n        for cc in cv2.findContours(crimson_closed')
a=s.index('            # STRICT WIND-UP VALIDATION')
s=s[:a]+'''            # Large horned brutes have much larger, fragmented torsos than
            # small chargers. Require a thick core and temporal agreement.
            if (520 <= c_area <= 1550 and 25 <= cbw <= 53 and 32 <= cbh <= 65
                    and n_er5_c >= 35 and n_rm_c >= .46*c_area
                    and c_area >= .63*cv2.contourArea(cv2.convexHull(cc))):
                brute_candidates.append(((cx0+cbw*.5)*.5, (cy0+cbh*.5)*.5))
'''+s[a:]
a=s.index('        # Predictive Wind-Up Matador')
s=s[:a]+'''        # Maintain a separate list so synthetic warnings never displace
        # measured dash velocities. Preserve the original aim across flashes.
        old_tracks = [(x+cam_dx_pre,y+cam_dy_pre,ux,uy,last,n)
                      for x,y,ux,uy,last,n in self._brute_tracks
                      if 0 < t_now-last < .135]
        self._brute_tracks = []
        for x,y in brute_candidates:
            dist = math.hypot(pgx_now-x,pgy_now-y)
            if not 15 < dist < 112:
                continue
            prev = min(old_tracks,key=lambda t: math.hypot(t[0]-x,t[1]-y),default=None)
            if prev and math.hypot(prev[0]-x,prev[1]-y) <= 9:
                old_tracks.remove(prev)
                ux,uy,n = prev[2],prev[3],prev[5]+1
            else:
                ux,uy,n = (pgx_now-x)/dist,(pgy_now-y)/dist,1
            self._brute_tracks.append((x,y,ux,uy,t_now,n))
        self._brute_tracks.extend(t for t in old_tracks if t[5]>=2)
        windups = [(x,y,ux,uy) for x,y,ux,uy,last,n in self._brute_tracks
                   if n>=2 and (pgx_now-x)*ux+(pgy_now-y)*uy > 10
                   and abs((pgx_now-x)*uy-(pgy_now-y)*ux)<32]
'''+s[a:]
s=s.replace('            "chargers_g": chargers_g,','            "chargers_g": chargers_g,\n            "brute_windups": windups,')
r.write_text(s,'utf8')
