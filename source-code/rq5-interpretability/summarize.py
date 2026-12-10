"""Summarize pre-action sensitivity and the three fresh full-current payload replays."""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
from paths import TEST_RESULTS as FRESH, WORK as HERE
from protocol import BITS,blocks


F=pd.read_csv(HERE/'windows.csv.gz',float_precision='round_trip')
N=len(F)
CURRENTS=np.arange(25,41)
BASE=F.selected_mA.to_numpy()
IDX=np.arange(N)
SPLIT=F.device_id.to_numpy()
WIDTH=F.width_GHz.to_numpy()

DRAWS=20
SEED=12102026
DELTA=0.1  # percentage point, in addition to agreeing in direction on all three payloads

def dump(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda a:a.item())+'\n')

def load_truth():
    ids=[];counts=[]
    for p in sorted((HERE/'counterfactual/windows').glob('*.npz')):
        with np.load(p) as z:
            ids.extend(z['ids']);counts.append(z['errors'])
    ix=pd.Index(ids)
    assert ix.is_unique and set(ids)==set(F.window_id) and N==1250
    cube=np.concatenate(counts)[ix.get_indexer(F.window_id)]
    assert cube.shape==(N,3,16) and (cube>=0).all() and (cube<=BITS).all()
    original=pd.read_csv(FRESH/'quality_window.csv.gz')
    index=pd.Index(F.window_id).get_indexer(original.window_id)
    np.testing.assert_array_equal(cube[index,original['repeat']-1,original.mA-25],original.errors)
    assert len(original)==63750
    return cube

def device_ci(diff, reference):
    # Paired bootstrap within the same device cohort; draw statistics are averaged before resampling.
    grouped=pd.DataFrame({'device':SPLIT,'width':WIDTH,'diff':diff,'ref':reference}).groupby(['width','device']).sum()
    rng=np.random.default_rng(SEED)
    change=np.zeros(10000); base=np.zeros_like(change)
    for _,g in grouped.groupby(level=0):
        ids=rng.integers(len(g),size=(len(change),len(g)))
        change+=g['diff'].to_numpy()[ids].sum(1);base+=g['ref'].to_numpy()[ids].sum(1)
    return np.percentile(100*change/base,[2.5,97.5]).tolist()

def main():
    cube=load_truth(); count=cube.sum(axis=1)
    den=3*BITS*N
    per=3*BITS
    base=count[IDX,BASE-25]
    with np.load(HERE/'curves.npz') as z:
        np.testing.assert_array_equal(z['ids'],F.window_id); q=z['relative_error_pp']
    prop=pd.read_csv(HERE/'sensitivity_draws.csv')
    aggregate=[]
    draw_quality=[]
    for (scheme,name),g in prop.groupby(['scheme','feature']):
        with np.load(HERE/'decisions'/f'{scheme}_{name}.npz') as z:
            np.testing.assert_array_equal(z['ids'],F.window_id);a=z['currents'].astype(int)
        assert a.shape==(DRAWS,N)
        for block in blocks(F):assert (a[:,block].sum(1)==36*len(block)).all()
        loss=count[IDX[None,:],a-25]-base
        mean_loss=loss.mean(0)
        cy=100*loss.sum(1)/den
        est=g.same_budget_change_pct
        aggregate.append({'scheme':scheme,'feature':name,'matching_draws':len(g),
                          'same_budget_change_pct':est.mean(),'change_draw_p05':est.quantile(.05),'change_draw_p95':est.quantile(.95),
                          'trajectory_change_pct':g.trajectory_change_pct.mean(),'mean_abs_mA':g.same_budget_mean_abs_mA.mean(),
                          'curve_delta_pp':g.curve_diff_pp.mean(),'input_changed_pct':g.different_input_pct.mean(),
                          'extra_errors_per_million':mean_loss.sum()*1e6/den,
                          'BER_delta_pp':cy.mean(),'relative_errors_delta_pct':100*mean_loss.sum()/base.sum(),
                          **dict(zip(['device_lo_relative_pct','device_hi_relative_pct'],device_ci(mean_loss,base)))})
        draw_quality.extend({'scheme':scheme,'feature':name,'draw':j,'BER_delta_pp':k} for j,k in enumerate(cy))
    sen=pd.DataFrame(aggregate).sort_values(['scheme','same_budget_change_pct'],ascending=[True,False])
    sen.to_csv(HERE/'feature_summary.csv',index=False)
    pd.DataFrame(draw_quality).to_csv(HERE/'perturbed_payload_scores.csv',index=False)

    diffs=cube[:,:,15]-cube[:,:,7]; diff=diffs.sum(1)
    direction=np.sign(diff)
    robust=(np.all(diffs>0,axis=1)|np.all(diffs<0,axis=1)) & (100*np.abs(diff)/per>=DELTA)
    pred=q[:,15]-q[:,7]
    outcome=F[['window_id','state_id','device_id','width_GHz','horizon_s','rf_GHz','board_read_C','rss_ref_dBm']].copy()
    outcome['delta_pp_40_minus_32']=100*diff/per
    outcome['errors_32']=count[:,7];outcome['errors_40']=count[:,15];outcome['strong_repeatable']=robust
    outcome['predicted_delta_pp_40_minus_32']=pred
    outcome.to_csv(HERE/'physical_windows.csv.gz',index=False)
    groups=[('all','all',np.ones(N,dtype=bool))]
    for col in ['width_GHz','horizon_s']:
        for val in sorted(F[col].unique()): groups.append((col,str(val),F[col].to_numpy()==val))
    for name, masks in [('rf_GHz',[('3-10',F.rf_GHz<=10),('11-16',F.rf_GHz>=11)]),
                        ('board_C',[('<25',F.board_read_C<25),('25-<35',F.board_read_C.between(25,35,inclusive='left')),('>=35',F.board_read_C>=35)]),
                        ('rss_ref_dBm',[('<-92',F.rss_ref_dBm< -92),('-92 to <-89',F.rss_ref_dBm.between(-92,-89,inclusive='left')),('>=-89',F.rss_ref_dBm>= -89)])]:
        groups.extend((name,k,np.asarray(v)) for k,v in masks)
    groups.extend(('width_hold',f'{w}/{h}',(F.width_GHz==w)&(F.horizon_s==h))
                  for w in sorted(F.width_GHz.unique()) for h in sorted(F.horizon_s.unique()))
    data=[]
    for field,group,mask in groups:
        mask=np.asarray(mask)
        if not mask.any(): continue
        strong=mask&robust
        data.append(dict(factor=field,group=group,windows=mask.sum(),devices=F.loc[mask,'device_id'].nunique(),
                         bias40_lower=(mask&(diff<0)).sum(),bias32_lower=(mask&(diff>0)).sum(),tied=(mask&(diff==0)).sum(),
                         stable40=(strong&(diff<0)).sum(),stable32=(strong&(diff>0)).sum(),ambiguous=(mask&~robust).sum(),
                         ber32_pct=100*count[mask,7].sum()/(per*mask.sum()),ber40_pct=100*count[mask,15].sum()/(per*mask.sum()),
                         agreement_stable=(strong&(np.sign(pred)==direction)).sum(),predicted_ties_stable=(strong&(pred==0)).sum(),
                         higher40_correct=(strong&(diff<0)&(pred<0)).sum(),lower32_correct=(strong&(diff>0)&(pred>0)).sum()))
    pd.DataFrame(data).to_csv(HERE/'physical_groups.csv',index=False)
    # Only compare different holds when the same initial state AND all seven observations match.
    pair_cases=[]
    initial_columns=['device_id','width_GHz','rf_GHz','board_read_C','board_change_60s_K',
                     'current_mA','rss_ref_dBm','combined_W','scatter']
    initial_values=F[initial_columns].to_numpy()
    for state, group in F.groupby('state_id'):
        within=group.sort_values('horizon_s')
        for i,j in itertools.combinations(within.index,2):
            if not np.array_equal(initial_values[i],initial_values[j]):
                raise ValueError(f'Hold pair has unequal starting observations: {state}')
            pair_cases.append([state,F.device_id[i],F.width_GHz[i],F.horizon_s[i],F.horizon_s[j],100*diff[i]/per,100*diff[j]/per,
                               bool(robust[i] and robust[j]),bool(direction[i]*direction[j]<0),bool(pred[i]*pred[j]<0)])
    pairs=pd.DataFrame(pair_cases,columns=['state','device','width','short_s','long_s','delta_short_pp','delta_long_pp','both_stable','reversal','predicted_reversal'])
    pairs.to_csv(HERE/'hold_pairs.csv',index=False)
    stable=pairs[pairs.both_stable];switched=stable[stable.reversal]
    counts=pairs.groupby(['short_s','long_s']).apply(lambda g:pd.Series(dict(pairs=len(g),reversal=g.reversal.sum(),both_stable=g.both_stable.sum(),strong_switch=(g.both_stable&g.reversal).sum())), include_groups=False)
    counts.to_csv(HERE/'hold_pairs_summary.csv')
    # Compare feasible one-window minimization and BOLT on complete equal-budget trajectories.
    greedy=np.zeros(N,int)
    for block in blocks(F):
        r=36*len(block)
        for j,i in enumerate(block):
            left=len(block)-j-1
            feasible=(CURRENTS+25*left<=r)&(CURRENTS+40*left>=r)
            greedy[i]=CURRENTS[np.argmin(np.where(feasible,q[i],np.inf))];r-=greedy[i]
        assert r==0
    active=F.feasible_low<F.feasible_high
    gap=F.estimated_local_tradeoff_pp.to_numpy()
    policies={}; policy_windows=pd.DataFrame({'window_id':F.window_id})
    for name,action in [('BOLT',BASE),('fixed36',np.full(N,36,int)),('feasible_greedy',greedy)]:
        perwin=count[IDX,action-25]
        by_repeat=cube[IDX,:,action-25].sum(0)
        policies[name]=dict(errors=int(perwin.sum()),BER_pct=100*perwin.sum()/den,per_batch_errors=by_repeat.tolist(),
                            decisions_different=int((BASE!=action).sum()),gain_of_BOLT_pct=100*(1-base.sum()/perwin.sum()),
                            gain_device_ci=device_ci(perwin-base,perwin))
        policy_windows[name+'_mA']=action;policy_windows[name+'_errors']=perwin
    policy_windows.to_csv(HERE/'budget_policies.csv.gz',index=False)
    dump('overview.json',dict(windows=N,devices=len(set(SPLIT)),scored_bits_per_policy=den,all_current_label_cells=int(cube.size),groups=len(list(blocks(F))),
          register='post-hoc descriptive exploration on existing 20 scoring devices and same 3 fresh business batches; no refit',
          draws=DRAWS,seed=SEED,threshold_pp=DELTA,policies=policies,
          budget=dict(multichoice=int(active.sum()),forced=int((~active).sum()),strict_tradeoff=int((gap>1e-9).sum()),
                      unconstrained_curve_min_infeasible=int(((F.curve_min_mA<F.feasible_low)|(F.curve_min_mA>F.feasible_high)).sum())),
          hold=dict(n_states=int(F.state_id.nunique()),multi_states=int(pairs.state.nunique()),pair_count=len(pairs),stable_pairs=len(stable),stable_reversals=len(switched),
                    number_states_with_a_stable_reversal=int(switched.state.nunique()),number_devices_with_a_stable_reversal=int(switched.device.nunique())),
          all_action_min=dict(tie_for_min=int(((count==count.min(1)[:,None]).sum(1)>1).sum()),
                              strict_interior_min=int((count[:,1:-1].min(1)<np.minimum(count[:,0],count[:,-1])).sum()))))
    print('All raw fresh scored records reconciled; descriptive analysis complete.')

if __name__=='__main__':main()
