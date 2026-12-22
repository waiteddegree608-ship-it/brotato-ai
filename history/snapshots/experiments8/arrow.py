import sys,cv2,time,win32gui
sys.path.insert(0,'.bgdeps')
from windows_capture import WindowsCapture
from cv_bot.win32_io import *
h=user32.FindWindowW(None,'Brotato')
assert h and win32gui.GetWindowText(h)=='Brotato'
print(h,get_client_rect_screen(h),win32gui.GetWindowRect(h),is_foreground(h))
c=WindowsCapture(window_hwnd=h,cursor_capture=False)
frames=[]
@c.event
def on_frame_arrived(frame,control):
 frames[:]=[frame.frame_buffer.copy()]
@c.event
def on_closed():
 pass
ctrl=c.start_free_threaded()
time.sleep(1)
print(frames[-1].shape)
for i,x in enumerate((538,323)):
 vk,sc=[(39,77),(37,75)][i]
 win32gui.PostMessage(h,256,vk,(sc<<16)|1|0x1000000)
 time.sleep(.10)
 win32gui.PostMessage(h,257+0,vk,(sc<<16)|1|0x1000000|0xc0000000)
 time.sleep(.4)
 print(is_foreground(h),frames[-1][-106,535])
 cv2.imwrite('arrow%d.png'%i,cv2.resize(frames[-1],(480,320)))
ctrl.stop()
