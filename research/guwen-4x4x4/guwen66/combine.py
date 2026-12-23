"""Translate the fourth-shell contractions to 16H-7054, then add inner directions."""
import sys
from pathlib import Path
import numpy as np


def combine(work):
    b=np.fromfile(work/'basis.bin', '<i8').reshape(-1,19)
    c=np.fromfile(work/'joint/inner.bin','<i8').reshape(-1,19)
    assert (b[:,16]>0).all() and (c[:,16]<0).all()
    assert abs(b[:,14]).max()<2**48 and abs(b[:,15]).max()<2**60 and abs(b[:,18]).max()<2**60
    b[:,13]-=7054
    b[:,15]-=14108*b[:,14]
    b[:,18]-=7054*b[:,14]
    b[:,17]=0
    np.vstack([b,c]).tofile(work/'joint/basis.bin')


if __name__=='__main__':
    combine(Path(sys.argv[1]))
