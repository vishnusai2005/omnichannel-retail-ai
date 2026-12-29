from common import *
import numpy as np
from training.data import labels
def summarize(p,y):
    c=np.bincount(y*4+p.argmax(1),minlength=16).reshape(4,4)
    scores=2*c.diagonal()/(c.sum(1)+c.sum(0))
    return [round(v,5) for v in [np.trace(c)/c.sum(),scores.mean(),*scores,*list(c.sum(0)/c.sum())]]
if __name__=="__main__":
    y=labels('val')[:,0]
    for p in sorted(Path('experiments/v6').glob('A-*.npy')):
        print(p.name,summarize(np.load(p),y))
