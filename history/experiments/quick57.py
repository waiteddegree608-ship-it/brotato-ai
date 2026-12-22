from concurrent.futures import ProcessPoolExecutor
def run(i):
 from testsweep57 import run
 cases=[[(57,6,t,84) for t in (6,14,23,31,39,45)],[(57,9,t,72) for t in (10,24,32,41,49,54)],[(56,4,19,66),(56,5,23,66),(56,6,27,66),(48,6,35,66),(55,5,25,66),(52,6,21,66)]]
 run('check'+str(i),cases[i])
if __name__=='__main__':
 with ProcessPoolExecutor(3) as p:list(p.map(run,range(3)))
