from cv_bot.win32_io import *
import time,cv2
from rapidocr_onnxruntime import RapidOCR
h=find_brotato_hwnd();focus_window(h);time.sleep(.5)
assert is_foreground(h)
c=ScreenCapturer();f=c.grab_1280(*get_client_rect_screen(h));c.close()
for n in (3,):
 r=RapidOCR(intra_op_num_threads=n,inter_op_num_threads=1)
 t=time.time();items,_=r(f);print(time.time()-t,[i[1] for i in items][:30])
