"""Use the verified source_full kernel and the unchanged study design and sampling loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'temperature_edge_pilot'))
import edge
from production_kernel import source_full
from check_dataset import generator


def collect(args):
    edge.source_responses=source_full
    return generator.one_device(args)


def export(root):
    # A partial export can be replaced safely when an interrupted job is resumed.
    with TemporaryDirectory(dir=root) as tmp:
        stage=Path(tmp)
        for split in ('train','validation','test'):
            (stage/split).mkdir()
            (stage/split/'per_device').symlink_to(root/split/'per_device',target_is_directory=True)
        sizes=generator.write_tables(stage)
        for split in sizes:
            for name in ('observations.csv','simulation_only.csv','actions.csv.gz'):
                (stage/split/name).replace(root/split/name)
        (stage/'summary.json').replace(root/'summary.json')
    return sizes

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=18)
    args=p.parse_args()
    root=args.out.resolve()
    for split in ('train','validation','test'):
        (root/split/'per_device').mkdir(parents=True,exist_ok=True)
    tasks=[(*u,root) for u in generator.design() if not (root/u[1]/'per_device'/f'{u[0]}.npz').exists()]
    print('previously completed',200-len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(collect,j) for j in tasks]
        for i,j in enumerate(as_completed(jobs),1):
            print(200-len(tasks)+i,200,j.result(),flush=True)
    print(export(root),flush=True)
