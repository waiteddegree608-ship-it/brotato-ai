from pathlib import Path
src=Path("clips48.py").read_text("utf8")
src=src[:src.index("if __name__")].replace('takeover_backup.night47.carbon_planner','takeover_backup.night51.carbon_planner').replace('takeover_backup.night47.carbon_vision','cv_bot.carbon_vision').replace('if n==44','if False')
exec(src)
ROOT=Path('takeover_backup/night51')
BASE=[(51,11,893.05),(51,11,889.0),(51,11,874.38),(50,12,869.56),(49,11,872.36),(44,11,901.92),(27,11,741.24),(22,11,643.54),(42,11,855.68)]
CHECK=[(43,11,914.17),(31,11,678.49),(23,11,721.25),(24,11,749.96),(33,11,733.85),(1,11,724.38),(10,11,923.69),(2,11,774.42),(44,11,883.69),(43,11,894.52),(50,11,787.25),(1,12,809.2),(27,12,829.75),(4,11,779.51),(13,11,865.65),(28,11,726.55)]
def at(n,end):
    with cache(n,end).open('rb') as f:return pickle.load(f)
if __name__=='__main__':
    for clip in BASE+CHECK:generate(*clip)

