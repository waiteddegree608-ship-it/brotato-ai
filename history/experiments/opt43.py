from pathlib import Path
from textwrap import indent
b=Path('takeover_backup/night43')
s=(b/'carbon_vision.py').read_text('utf8')
i=s.index('        hp_red = (')
j=s.index('\n\n',i)
s=s[:i]+'''        # No overhead health ribbon is consulted at full health.
        hp_red = None
        if hud_hp_ratio < .97:
'''+indent(s[i:j],'    ')+s[j:]
s=s.replace('ext_red = hp_red[ey1:ey2, ex1:ex2]','ext_red = None if hp_red is None else hp_red[ey1:ey2, ex1:ex2]').replace('        hud_hp_ratio: float = 0.8,','        hud_hp_ratio: float = 0.8,\n        value=None,').replace('        value = cv2.extractChannel(hsv, 2)','        if value is None:\n            value = cv2.extractChannel(hsv, 2)').replace('        q_v = cv2.resize(cv2.extractChannel(hsv, 2),','        value = cv2.extractChannel(hsv, 2)\n        q_v = cv2.resize(value,').replace('dt, hud_hp_ratio=hp_ratio)','dt, hud_hp_ratio=hp_ratio, value=value)')
s=s.replace('np.ones((H_WORK, W_WORK), dtype=np.uint8) * 255','np.full((H_WORK, W_WORK), 255, dtype=np.uint8)').replace('        red_raw = m_red1 | m_red2','        red_raw = cv2.bitwise_or(m_red1, m_red2, dst=m_red1)\n        del m_red2')
s=s.replace('        fg_base = cv2.subtract(cv2.bitwise_or(diff_bin, dark_outline),','        outline_or_diff = cv2.bitwise_or(diff_bin, dark_outline)\n        fg_base = cv2.subtract(outline_or_diff,').replace('cv2.bitwise_or(cv2.bitwise_or(diff_bin, dark_outline), ui_bright)','cv2.bitwise_or(outline_or_diff, ui_bright)')
s=s.replace('cv2.dilate(thin_digit_strokes, self._k3, iterations=2)','cv2.dilate(thin_digit_strokes, self._k5)')
for m,k in [('ui_digit_cand','_k5'),('ui_bright','_k5'),('white_or_vig','_k3')]:
 s=s.replace(f'cv2.dilate(cv2.erode({m}, self.{k}, iterations=1), self.{k}, iterations=1)',f'cv2.morphologyEx({m}, cv2.MORPH_OPEN, self.{k})')
(b/'trial.py').write_text(s,'utf8')
