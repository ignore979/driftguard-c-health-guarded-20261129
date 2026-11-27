"""Bounded, class-balanced memory of authorized A training rows only."""
import hashlib
import numpy as np
from zhixun.data import Dataset
from zhixun.a_next_round import train_candidate
from zhixun.a_gas_runtime import fit_gas_head
def selected(data,indices):
    ix=np.asarray(indices,dtype=int)
    return Dataset(tuple(data.ids[i] for i in ix),data.x[ix],data.y[ix],data.groups)
def merge_training(current,previous=None,*,forbidden_ids=(),cap=2048):
    if type(cap) is not int or cap<18:raise ValueError('Training memory must support all six classes')
    forbidden=set(forbidden_ids)
    if set(current.ids)&forbidden:raise ValueError('Current training overlaps validation')
    if len(set(current.ids))!=len(current.ids):raise ValueError('Duplicate current training IDs')
    if previous is None:combined=current;past=0
    else:
        lookup={key:i for i,key in enumerate(current.ids)};keep=[]
        for i,key in enumerate(previous.ids):
            if key in forbidden:continue
            if key in lookup:
                j=lookup[key]
                if previous.y[i]!=current.y[j] or not np.array_equal(previous.x[i],current.x[j]):
                    raise ValueError('A training ID changed its feature/target values')
            else:keep.append(i)
        # Current rows are never downsampled; extra replay overhead is bounded.
        if len(keep)>cap:
            keep=balanced_indices(previous,keep,cap)
        past=len(keep)
        combined=current if not keep else Dataset(current.ids+tuple(previous.ids[i] for i in keep),
           np.concatenate((current.x,previous.x[keep])),np.concatenate((current.y,previous.y[keep])),current.groups|previous.groups)
    memory=combined if len(combined.ids)<=cap else selected(combined,balanced_indices(combined,list(range(len(combined.ids))),cap))
    return combined,memory,{'current_rows':len(current.ids),'replayed_past_rows':past,'readout_rows':len(combined.ids),
                          'stored_rows':len(memory.ids),'memory_cap':cap,'validation_rows_used_for_fitting':0}
def balanced_indices(data,indices,cap):
    groups={k:[] for k in range(6)}
    for i in indices:groups[int(data.y[i])].append(i)
    for k in groups:groups[k].sort(key=lambda i:hashlib.sha256(('DG-A-memory42/'+data.ids[i]).encode()).digest())
    out=[];position=0
    while len(out)<cap:
        added=False
        for k in groups:
            if position<len(groups[k]) and len(out)<cap:out.append(groups[k][position]);added=True
        if not added:break
        position+=1
    return sorted(out)
def replay_candidate(parent,current,readout,round_index,deadline):
    # Native Adam still sees only the current authorized projection. Memory
    # only refits the original 65% shape readout; no new predictor at inference.
    m,losses,info=train_candidate(parent,current,round_index,deadline,defer_readout=True)
    m,fit=fit_gas_head(m,readout.x,readout.y)
    info['gas_readout']=fit;info['readout_memory_rows']=len(readout.ids)
    return m,losses,info
