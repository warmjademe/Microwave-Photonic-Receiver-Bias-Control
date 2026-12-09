"""Reproduce the final selection from the archived four-hold parent data."""
from pathlib import Path
import gzip,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source-code/data-generation/bias_passband_wide'))
import make_compact as sampler
sampler.PARENT=ROOT/'data/four_holds'
TARGET=ROOT/'data/compact200k'
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for split,count in sampler.WINDOWS.items():
            folder=Path(work)/split
            audit,_,_=sampler.make_split(split,count,folder)
            for name in sampler.FILES:
                def content(p):
                    return gzip.open(p,"rb").read() if p.suffix==".gz" else p.read_bytes()
                assert content(folder/name)==content(TARGET/split/name), (split,name)
            print(split, audit)
