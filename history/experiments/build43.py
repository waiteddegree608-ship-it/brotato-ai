from pathlib import Path
import re
b=Path('takeover_backup/night43')
s=(b/'carbon_vision.py').read_text('utf8')
s=s.replace('        hud_hp_ratio: float = 0.8,','        hud_hp_ratio: float = 0.8,\n        planes=None,').replace('        red_raw[:60, :118] = 0','        hue, sat, value = cv2.split(hsv) if planes is None else planes\n        red_raw[:60, :118] = 0').replace('        value = cv2.extractChannel(hsv, 2)\n','').replace('cv2.extractChannel(hsv, 2), (160, 100)','value, (160, 100)').replace('dt, hud_hp_ratio=hp_ratio)','dt, hud_hp_ratio=hp_ratio, planes=(hue, sat, value))').replace('        m_red1 = cv2.inRange','        # Split once for repeated full-frame masks. Use interleaved HSV for small ROIs.\n        hue, sat, value = cv2.split(hsv)\n        m_red1 = cv2.inRange')
i=s.index('    def _find_player(')
def plane(m):
 args=list(map(int,m.groups()))
 return '('+' & '.join(f'cv2.inRange({name}, {lo}, {hi})' for name,lo,hi,maxv in zip(['hue','sat','value'],args[:3],args[3:],[179,255,255]) if lo>0 or hi<maxv)+')'
s=s[:i]+re.sub(r'cv2.inRange\(hsv, \((\d+), (\d+), (\d+)\), \((\d+), (\d+), (\d+)\)\)',plane,s[i:])
s=s.replace('cv2.bitwise_or(diff_bin, dark_outline), thin_digit_with_outline','outline_or_diff, thin_digit_with_outline').replace('        fg_base = cv2.subtract(outline_or_diff','        outline_or_diff = cv2.bitwise_or(diff_bin, dark_outline)\n        fg_base = cv2.subtract(outline_or_diff').replace('cv2.bitwise_or(cv2.bitwise_or(diff_bin, dark_outline), ui_bright)','cv2.bitwise_or(outline_or_diff, ui_bright)')
(b/'trial.py').write_text(s,'utf8')
