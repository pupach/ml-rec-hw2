from pathlib import Path
import csv,gzip,json,random,pickle,sys
from collections import Counter
import numpy as np

SEED=42

def locate_data():
    import os
    candidates=[Path(os.environ['ZEN_DATA_DIR'])] if 'ZEN_DATA_DIR' in os.environ else []
    candidates += [Path('data'),Path('../data'),Path('.'),Path.home()/'Downloads'/'zen_dataset'/'zen_dataset']
    for p in candidates:
        if (p/'user_ratings.gz').exists() and (p/'item_meta.gz').exists(): return p.resolve()
    raise FileNotFoundError('Set ZEN_DATA_DIR to the folder containing user_ratings.gz and item_meta.gz')

def load_sample(data, sample_size=18000, seed=SEED):
    csv.field_size_limit(sys.maxsize)
    rng=random.Random(seed)
    users=[]; eligible=0; n=0; tr_count=Counter(); te_count=Counter(); tr_items=set(); te_items=set(); lengths=[]; train_pop=Counter()
    with gzip.open(data/'user_ratings.gz','rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            tr=json.loads(row['trainRatings'].replace("'",'"')); te=json.loads(row['testRatings'].replace("'",'"'))
            n+=1; tr_count.update(tr.values()); te_count.update(te.values()); tr_items.update(tr); te_items.update(te); lengths.append(len(tr)); train_pop.update(tr.keys())
            # Train-only eligibility; preserve original test, including missing positives.
            if len(tr)>=20 and sum(v==1 for v in tr.values())>=4 and sum(v==0 for v in tr.values())>=4:
                eligible+=1
                v=(row['userId'], {int(k):v for k,v in tr.items()}, {int(k):v for k,v in te.items()})
                if len(users)<sample_size: users.append(v)
                else:
                    j=rng.randrange(eligible)
                    if j<sample_size: users[j]=v
            if n%25000==0: print('Parsed',n,flush=True)
    stats=dict(users=n,eligible=eligible,train_ratings=tr_count,test_ratings=te_count,train_items=len(tr_items),test_items=len(te_items),union_items=len(tr_items|te_items),lengths=np.array(lengths),popularity=np.array(list(train_pop.values())))
    return sorted(users,key=lambda x:x[0]),stats

def split_users(users,seed=SEED):
    rng=np.random.default_rng(seed); result=[]
    for uid,train,test in users:
        parts=[{}, {}, {}]
        for label in (0,1):
            ids=np.array(sorted(k for k,v in train.items() if v==label),dtype=np.int64); rng.shuffle(ids)
            n=len(ids); k=max(1,int(n*.2)); h=n-2*k
            for group,items in zip(parts,(ids[:h],ids[h:h+k],ids[h+k:])): group.update({int(i):label for i in items})
        result.append((uid,*parts,test))
    return result

def load_metadata(data, ids):
    csv.field_size_limit(sys.maxsize); out={}
    with gzip.open(data/'item_meta.gz','rt',encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            i=int(row['itemId'])
            if i in ids and i not in out:
                title=row.get('title') or ''; body=row.get('content') or ''
                if title.strip() or body.strip(): out[i]=(title[:400],body[:2400])
    return out

def prepare(data,cache,sample_size=18000,catalog_size=14000,seed=SEED):
    cache.mkdir(exist_ok=True,parents=True); path=cache/f'prepared_{sample_size}_{catalog_size}_{seed}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    users,stats=load_sample(data,sample_size,seed); splits=split_users(users,seed)
    counts=Counter(i for _,h,*_ in splits for i in h)
    # Request more than catalog cap to allow removal of missing metadata.
    pool=[i for i,c in sorted(counts.items(),key=lambda x:(-x[1],x[0]))[:catalog_size*2]]
    meta=load_metadata(data,set(pool)); ids=[i for i in pool if i in meta][:catalog_size]
    result=(users,stats,splits,ids,{i:meta[i] for i in ids})
    with path.open('wb') as f:pickle.dump(result,f)
    return result

if __name__=='__main__':
    import time
    t=time.time(); result=prepare(locate_data(),Path('cache')); print('Done',len(result[0]),len(result[3]),time.time()-t,flush=True)
