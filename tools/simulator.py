import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"source-code/data-generation/bias_passband_wide"))
from simulate_wide import ACTION, DEVICE, SEED, g, mids, state_objects, counts, halves, observe
def state_info(row,design):
    d=int(row.device_id)
    grid=str(row.state_id).split('-',1)[1]
    if grid.startswith('G'):
        seed=[SEED,1,d,int(grid[1:])]
    else:
        w,f,h,slot,trial=map(int,grid[1:].split('-'))
        assert (w,f,h)==(row.width_GHz,row.rf_GHz,row.horizon_s)
        seed=[SEED,2,('train','validation','test').index(DEVICE[d][0]),w,f,h,slot,trial,d]
    return (row.rf_GHz,design.target_plate_C,design.start_plate_C,int(design.previous_mA),
            int(row.current_mA),design.injected_dBm,0), seed
