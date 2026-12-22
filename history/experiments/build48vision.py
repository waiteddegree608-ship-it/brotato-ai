from audit48 import ROOT
import textwrap
s=(ROOT/'carbon_vision.py').read_text('utf8')
a=s.index('        _, v_jump40')
b=s.index('        w_ring_mask[:60',a)
block=''.join(l for l in s[a:b].splitlines(True) if not any(u in l for u in ('_, ui_black =','ui_black_dil =','wood_sling =')))
block=block.replace('ui_black_dil','ui_black_dil[roi]').replace('wood_sling','wood_sling[roi]').replace('white_or_vig','white_or_vig[roi]')
for name in ['v_sub_u8','vig_zone_u8','hsv','red_dil','value']:
 block=block.replace(name,name+'[roi]')
s=s[:a]+'''        # Lazy ring queries. A 5x5 erosion and two dilations have total radius
        # six. Include a halo and use the original full-frame fallback on loss.
        _, ui_black = cv2.threshold(value, 28, 255, cv2.THRESH_BINARY_INV)
        ui_black_dil = cv2.dilate(ui_black, self._k3, iterations=1)
        wood_sling = cv2.bitwise_and(cv2.inRange(hsv, (7, 45, 46), (28, 235, 225)), ui_black_dil)
        white_or_vig = np.empty_like(value)
        w_ring_mask = np.empty_like(value)
        ready = None
        def ring_window(x1=0, y1=0, x2=W_WORK, y2=H_WORK):
            nonlocal ready
            if ready and ready[0]<=x1 and ready[1]<=y1 and ready[2]>=x2 and ready[3]>=y2:
                return
            if ready:
                x1,y1,x2,y2 = 0,0,W_WORK,H_WORK
            x1,y1 = max(0,x1-32),max(0,y1-32)
            x2,y2 = min(W_WORK,x2+32),min(H_WORK,y2+32)
            ready = x1,y1,x2,y2
            roi = np.s_[max(0,y1-6):y2+6,max(0,x1-6):x2+6]
'''+textwrap.indent(block.replace('w_ring_mask =','w_ring_mask[roi] =')+s[b:s.index('        lut61 =',b)],'    ')+s[s.index('        lut61 =',b):]
s=s.replace('            w_sub = w_ring_mask','            ring_window(rx1_w,ry1_w,rx2_w,ry2_w)\n            w_sub = w_ring_mask').replace('            w_half = cv2.resize(w_ring_mask','            ring_window()\n            w_half = cv2.resize(w_ring_mask')
a=s.index('        # Pre-estimate Pebble');b=s.index('        cam_dx_640 =',a);c=s.index('\n',s.index('        cam_dy_640 =',b))
worker='    def _camera_motion(self, gray, px, py, toast_box, dt):\n'+s[a:b]+'        return gray_grid, cam_dx_pre, cam_dy_pre, cam_confident_pre\n\n'
s=s[:a]+'''        pgx_now, pgy_now = px * .5, py * .5
        motion = _MASK_POOL.submit(self._camera_motion, gray, px, py, toast_box, dt)'''+s[c:]
s=s.replace('    def analyze_640(',worker+'    def analyze_640(')
s=s.replace('        r_contours, _ = cv2.findContours(red_closed','''        gray_grid, cam_dx_pre, cam_dy_pre, cam_confident_pre = motion.result()
        cam_dx_640, cam_dy_640 = 2*cam_dx_pre, 2*cam_dy_pre
        r_contours, _ = cv2.findContours(red_closed''')
(ROOT/'vision.py').write_text(s,'utf8')
s=open('perf45.py',encoding='utf8').read().replace('night45.carbon_vision','night47.carbon_vision').replace('night45.trial','night47.vision').replace("('112107',805.7)","('115918',426.),('114125',770.),('112107',805.7)").replace('range(32)','range(48)')
open('perf48.py','w',encoding='utf8').write(s)
