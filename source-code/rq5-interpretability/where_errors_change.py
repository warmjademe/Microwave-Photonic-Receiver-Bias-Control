"""Locate the source of the pooled error difference, including groups in which the comparator wins."""
from paths import WORK
import numpy as np
import pandas as pd
from summarize import F, FRESH, BITS, load_truth, device_ci

def main():
    out=WORK
    cube=load_truth()
    count=cube.sum(axis=1)
    actions=pd.read_csv(FRESH/'actions.csv.gz').set_index('window_id').loc[F.window_id]
    i=np.arange(len(F))
    cols=[c for c in actions if c.startswith('baseline_')]
    assert len(cols)==13
    score=lambda c: count[i,actions[c].to_numpy()-25]
    ref=min(cols,key=lambda c:int(score(c).sum()))
    a=score('BOLT');b=score(ref); diff=b-a
    physical=count[:,15]-count[:,7]
    stable=(np.all(cube[:,:,15]>cube[:,:,7],axis=1)|np.all(cube[:,:,15]<cube[:,:,7],axis=1))&(abs(physical)*100/(3*BITS)>=.1)
    groups={'all':np.full(len(F),'all'), 'rf':np.where(F.rf_GHz<=10,'3-10','11-16'), 'width':F.width_GHz, 'hold':F.horizon_s,
            'temperature':np.select([F.board_read_C<25,F.board_read_C<35],['under25','25-under35'],default='35plus'),
            'power':np.select([F.rss_ref_dBm< -92,F.rss_ref_dBm< -89],['under-92','-92_to_under-89'],default='-89plus'),
            'direction40vs32':np.select([stable&(physical>0),stable&(physical<0)],['32better','40better'],default='unclear'),
            'device':F.device_id}
    rows=[];chosen=actions.BOLT.to_numpy();refa=actions[ref].to_numpy()
    for factor,v in groups.items():
        v=np.asarray(v)
        for label in np.unique(v):
            s=v==label;n=s.sum();den=3*BITS*n
            rows.append((ref,factor,label,n,round(100*a[s].sum()/den,7),round(100*b[s].sum()/den,7),b[s].sum()-a[s].sum(),(refa[s]!=chosen[s]).sum(),(diff[s]>0).sum(),(diff[s]<0).sum(),(diff[s]==0).sum(),int(diff[s].clip(min=0).sum()),int((-diff[s]).clip(min=0).sum())))
    frame=pd.DataFrame(rows,columns=['reference','factor','group','windows','BOLT_BER_pct','best_baseline_BER_pct','net_bits_saved','changed_selected_current','fewer_errors','more_errors','tied','gross_saved','gross_lost'])
    frame.to_csv(out/'where_BOLT_saves_bits.csv',index=False)
    report=frame[frame.factor=='all'].iloc[0]
    assert report.net_bits_saved==diff.sum()
    for _,v in frame.groupby('factor'):
        assert v.net_bits_saved.sum()==diff.sum() and v.windows.sum()==len(F)
    print(frame[frame.factor!='device'].to_string(index=False))
    print('Relative paired device bootstrap 95% interval',device_ci(diff,b))
    print('Device wins, losses, ties',[(frame[frame.factor=='device'].net_bits_saved.apply(np.sign)==j).sum() for j in (1,-1,0)])
    # Designate the two-current regime using two batches, and measure the policy difference on the third.
    folds=[]
    for j in range(3):
        train=np.delete(cube,j,axis=1)
        gaps=train[:,:,15]-train[:,:,7]
        effect=100*gaps.sum(axis=1)/(2*BITS)
        direction=np.select([np.all(gaps>0,axis=1)&(effect>=.1),np.all(gaps<0,axis=1)&(effect<=-.1)],['32better','40better'],default='unclear')
        held=cube[:,j,:];delta=held[i,refa-25]-held[i,chosen-25]
        for label in ['32better','40better','unclear']:
            mask=direction==label
            folds.append((j+1,label,mask.sum(),int(delta[mask].sum()),int(held[mask,7].sum()),int(held[mask,15].sum())))
    cross=pd.DataFrame(folds,columns=['scoring_batch','regime_by_other_two','windows','net_bits_saved','errors32','errors40'])
    cross.to_csv(out/'regime_cross_batch.csv',index=False)
    assert cross.net_bits_saved.sum()==diff.sum() and cross.windows.sum()==3*len(F)
    print(cross.to_string(index=False))
    regime=groups['direction40vs32']
    moves=np.select([chosen<refa,chosen>refa],['lower','higher'],default='same')
    detail=pd.DataFrame({'regime':regime,'motion_vs_baseline':moves,'bits_saved':diff,'bias':chosen,'baseline_bias':refa})
    attribution=detail.groupby(['regime','motion_vs_baseline']).agg(windows=('bits_saved','size'),net_bits_saved=('bits_saved','sum'),mean_bias=('bias','mean'),mean_baseline_bias=('baseline_bias','mean'))
    attribution.to_csv(out/'regime_selected_current.csv')
    print(attribution.to_string())

if __name__=='__main__':
    main()
