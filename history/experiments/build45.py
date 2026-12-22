from pathlib import Path
b=Path('takeover_backup/night45')
s=(b/'carbon_vision.py').read_text('utf8').replace('import math','import math\nfrom concurrent.futures import ThreadPoolExecutor',1)
s=s.replace('W_WORK = 640','''# A single bounded worker shares only read-only frame data and kernels.
# Each frame is joined before its masks are used. No stale-frame queue.
_MASK_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-masks")

W_WORK = 640''',1)
i=s.index('        diff_u8 =');j=s.index('        fg_mask =',i)
mask=s[i:j]
s=s[:i]+s[j:]
i=s.index('        crimson_raw = (');j=s.index(' & play_mask',i)
red=s[i:j].replace('crimson_raw =','crimson_pixels =')
s=s[:i]+'        crimson_raw = crimson_pixels'+s[j:]
i=s.index('        tele_raw = (');j=s.index('        vp_t_tele',i)
tele=s[i:j]
s=s[:i]+'''        (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
         thick_white_core, purple_mob_body, purple_bridged, purple_mob_keep,
         outline_or_diff, fg_base) = masks.result()
'''+s[j:]
s=s.replace('green_raw = cv2.inRange(hsv, (34, 80, 95), (88, 255, 255))','green_raw = green_pixels').replace('cv2.bitwise_and(cv2.inRange(hsv, (34, 72, 85), (92, 255, 255)), play_mask)','cv2.bitwise_and(green_ui_pixels, play_mask)')
i=s.index('        bg_local =');j=s.index('        bg_v =',i)
bg=s[i:j]
s=s[:i]+'''        masks = _MASK_POOL.submit(self._frame_masks, small, hsv, gray, q_small)
'''+s[j:]
i=s.index('    def analyze_640(')
s=s[:i]+'''    def _frame_masks(self, small, hsv, gray, q_small):
        """Independent color and foreground passes, concurrent with player tracking."""
'''+bg+mask+tele+red+'''
        green_pixels = cv2.inRange(hsv, (34, 80, 95), (88, 255, 255))
        green_ui_pixels = cv2.inRange(hsv, (34, 72, 85), (92, 255, 255))
        return (tele_raw, green_pixels, green_ui_pixels, crimson_pixels, ui_bright,
                thick_white_core, purple_mob_body, purple_bridged, purple_mob_keep,
                outline_or_diff, fg_base)

'''+s[i:]
(b/'trial.py').write_text(s,'utf8')
s=Path('perf43.py').read_text('utf8').replace('night43','night45').replace("in [('104000'","in [('112107',805.7),('110201',899.75),('104000'").replace('range(48)','range(32)').replace('print(len(tot)',"print('mean',np.mean(tot,axis=0));print(len(tot)")
Path('perf45.py').write_text(s,'utf8')
