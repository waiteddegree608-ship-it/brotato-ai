"""Run only between live games. Compare the same vision frames with the wall fix."""
from pathlib import Path
import subprocess,sys
from pack56 import root
src=Path("cv_bot/carbon_planner.py").read_text("utf8")
assert Path("cv_bot/carbon_breakout.py").read_bytes()==(root/"carbon_breakout.py").read_bytes()
src=src.replace("from cv_bot import carbon_collect, carbon_breakout","from cv_bot import carbon_collect\nfrom takeover_backup.night56 import wall57 as carbon_breakout")
(root/"wallplanner.py").write_text(src,"utf8")
s=Path("testmix56.py").read_text("utf8").split("if __name__")[0]
s=s.replace("takeover_backup.night56.carbon_planner","cv_bot.carbon_planner").replace("night56.mixed","night56.wallplanner")
s+="\nrun('wall57',[(56,11,54,177),(54,11,55,140),(51,11,36,130),(1,11,34,100),(50,11,43,100),(57,11,38,140)])\n"
exec(compile(s,"compare57","exec"))
