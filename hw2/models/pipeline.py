from dataclasses import dataclass
from collections import Counter
from itertools import islice
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from catboost import CatBoostClassifier, CatBoostRanker
from catboost.utils import get_gpu_device_count
from threadpoolctl import threadpool_limits

@dataclass(frozen=True)
class Config:
    seed: int=42
    sample_size: int=18000
    catalog_size: int=14000
    factors: int=32
    als_iterations: int=6
    als_alpha: float=20.
    als_reg: float=.1
    neighbors: int=45
    lexical_neighbors: int=25
    graph_neighbors: int=40
    M: int=300
    K: int=10
    threads: int=6
    label_lex: float=.20
    label_sem: float=.55
    pair_train_cap: int=250000
    attr_train_cap: int=500000
    rank_train_fraction: float=.50
    min_recall_retention: float=.85
    min_full_list_retention: float=.98
    device: str='auto'

PAIR_FEATURES=['als_cos','graph_cos','title_word_cos','body_word_cos','log_anchor_views','log_candidate_views','anchor_ctr','candidate_ctr','log_anchor_likes','log_candidate_likes','from_als','from_text','from_graph','from_title']
USER_FEATURES=['rel_max','rel_mean','attr_max','attr_mean','attr_rel_max','matches','anchor_share','candidate_log_views','candidate_ctr','candidate_log_likes','history_likes','history_views']

def indexed(splits, ids):
    lookup={v:i for i,v in enumerate(ids)}
    # Keep original histories and test externally; only transform modeling inputs.
    return [(uid,*[{lookup[i]:v for i,v in part.items() if i in lookup} for part in (h,a,v)]) for uid,h,a,v,_ in splits],lookup

def history_matrices(data, n):
    rr=[]; cc=[]; vv=[]
    for u,(_,h,_,_) in enumerate(data):
        rr.extend([u]*len(h)); cc.extend(h); vv.extend(h.values())
    views=sparse.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(data),n))
    pos=sparse.csr_matrix((np.asarray(vv,np.float32),(rr,cc)),shape=views.shape); pos.eliminate_zeros()
    return views,pos

def gpu_enabled(cfg):
    return cfg.device.upper() != 'CPU' and get_gpu_device_count() > 0


def als_gpu(pos, cfg):
    """Batched implicit ALS on CUDA, using padded CSR rows, not a dense U×I matrix."""
    torch.manual_seed(cfg.seed)
    device=torch.device('cuda:0')
    rng=np.random.default_rng(cfg.seed)
    items=torch.as_tensor(rng.normal(0,.01,(pos.shape[1],cfg.factors)).astype(np.float32),device=device)
    users=torch.zeros((pos.shape[0],cfg.factors),device=device)
    eye=torch.eye(cfg.factors,device=device)*cfg.als_reg
    def step(matrix,fixed,out):
        base=fixed.T@fixed+eye
        ix=torch.as_tensor(matrix.indices.astype(np.int64),device=device)
        for s in range(0,len(out),256):
            e=min(s+256,len(out))
            lengths=np.diff(matrix.indptr[s:e+1])
            width=int(lengths.max(initial=0))
            if not width:
                out[s:e].zero_()
                continue
            offsets=torch.arange(width,device=device)[None,:]
            mask=offsets < torch.as_tensor(lengths,device=device)[:,None]
            loc=torch.as_tensor(matrix.indptr[s:e].astype(np.int64),device=device)[:,None]+offsets
            loc=loc.masked_fill(~mask,0)
            v=fixed[ix[loc]]*mask[...,None]
            lhs=base+cfg.als_alpha*(v.transpose(1,2)@v)
            rhs=(1+cfg.als_alpha)*v.sum(dim=1)
            out[s:e]=torch.linalg.solve(lhs,rhs.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        pt=pos.T.tocsr()
        for it in range(cfg.als_iterations):
            step(pos,items,users); step(pt,users,items)
            print(f'ALS GPU {it+1}/{cfg.als_iterations}',flush=True)
        result=torch.nn.functional.normalize(items).cpu().numpy()
    del items,users
    torch.cuda.empty_cache()
    return result


def als(pos, cfg):
    # Hu-Koren-Volinsky implicit ALS: all absent entries p=0,c=1;
    # likes p=1,c=1+alpha. Fit only the history matrix.
    if cfg.device.upper() != 'CPU' and torch.cuda.is_available():
        return als_gpu(pos,cfg)
    rng=np.random.default_rng(cfg.seed)
    items=rng.normal(0,.01,(pos.shape[1],cfg.factors)).astype(np.float32)
    users=np.zeros((pos.shape[0],cfg.factors),np.float32)
    eye=np.eye(cfg.factors,dtype=np.float32)*cfg.als_reg
    def step(matrix,fixed,out):
        base=fixed.T@fixed+eye
        for start in range(0,len(out),512):
            end=min(start+512,len(out)); lhs=np.broadcast_to(base,(end-start,*base.shape)).copy(); rhs=np.zeros((end-start,cfg.factors),np.float32)
            for row in range(start,end):
                v=fixed[matrix.indices[matrix.indptr[row]:matrix.indptr[row+1]]]
                lhs[row-start]+=cfg.als_alpha*(v.T@v)
                rhs[row-start]=(1+cfg.als_alpha)*v.sum(axis=0)
            out[start:end]=np.linalg.solve(lhs,rhs[...,None]).squeeze(-1)
    pt=pos.T.tocsr()
    with threadpool_limits(limits=cfg.threads):
        for it in range(cfg.als_iterations):
            step(pos,items,users); step(pt,users,items)
            print(f'ALS {it+1}/{cfg.als_iterations}',flush=True)
    return normalize(items)

def text_features(meta,ids,cfg):
    titles=[meta[i][0] or meta[i][1][:180] for i in ids]; bodies=[meta[i][1] or meta[i][0] for i in ids]
    title=TfidfVectorizer(ngram_range=(1,2),max_features=35000,min_df=2,dtype=np.float32).fit_transform(titles)
    body=TfidfVectorizer(ngram_range=(1,1),max_features=60000,min_df=2,dtype=np.float32,sublinear_tf=True).fit_transform(bodies)
    # Independent weak lexical annotation: character n-grams in titles.
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=60000,min_df=2,dtype=np.float32).fit_transform(titles)
    with threadpool_limits(limits=cfg.threads):
        sem=normalize(TruncatedSVD(n_components=96,n_iter=5,random_state=cfg.seed).fit_transform(body).astype(np.float32))
    return title,body,char,sem

def row_cos(mat,a,b):
    if sparse.issparse(mat):return np.asarray(mat[a].multiply(mat[b]).sum(axis=1)).ravel()
    return np.einsum('ij,ij->i',mat[a],mat[b])

def topk(scores,k):
    ix=np.argpartition(scores,-k,axis=1)[:,-k:]
    vals=np.take_along_axis(scores,ix,axis=1)
    # deterministic by item index for score ties within the selected block
    order=np.lexsort((ix,-vals),axis=1)
    return np.take_along_axis(ix,order,axis=1),np.take_along_axis(vals,order,axis=1)

def build_pairs(views,pos,meta,ids,cfg):
    n=len(ids); nviews=np.asarray(views.sum(axis=0)).ravel(); likes=np.asarray(pos.sum(axis=0)).ravel(); ctr=(likes+2)/(nviews+8)
    emb=als(pos,cfg); title,body,char,sem=text_features(meta,ids,cfg)
    # Resource allocation graph: each user's contribution inversely proportional
    # to the number of liked items; item columns L2-normalized.
    deg=np.asarray(pos.sum(axis=1)).ravel(); weighted=normalize(pos.multiply((1/np.sqrt(np.maximum(deg,1)))[:,None]).T.tocsr())
    frames=[]
    dense_gpu={}
    if cfg.device.upper()!='CPU' and torch.cuda.is_available():
        dense_gpu={1:torch.as_tensor(emb,device='cuda'),2:torch.as_tensor(sem,device='cuda')}
        print('Dense ALS/LSA cosine: GPU; sparse TF-IDF/graph cosine: CPU',flush=True)
    with threadpool_limits(limits=cfg.threads):
        for s in range(0,n,256):
            e=min(s+256,n); rows=np.arange(s,e); sources=[]
            for bit,mat,k in [(1,emb,cfg.neighbors),(2,sem,cfg.neighbors),(4,weighted,cfg.graph_neighbors),(8,title,cfg.lexical_neighbors)]:
                sim=(dense_gpu[bit][s:e]@dense_gpu[bit].T).cpu().numpy() if bit in dense_gpu else mat[s:e]@mat.T
                if sparse.issparse(sim):sim=sim.toarray()
                sim[np.arange(e-s),rows]=-np.inf
                nn,sc=topk(sim,min(k,n-1)); good=sc>0
                sources.append(pd.DataFrame({'a':np.repeat(rows,nn.shape[1])[good.ravel()],'b':nn.ravel()[good.ravel()],'source':bit}))
            p=pd.concat(sources,ignore_index=True).groupby(['a','b'],sort=True,as_index=False).source.sum()
            a=p.a.to_numpy(); b=p.b.to_numpy(); src=p.source.to_numpy()
            p=p.drop(columns='source'); p['als_cos']=row_cos(emb,a,b); p['graph_cos']=row_cos(weighted,a,b)
            p['title_word_cos']=row_cos(title,a,b); p['body_word_cos']=row_cos(body,a,b)
            for col,arr in [('views',nviews),('likes',likes)]:
                p[f'log_anchor_{col}']=np.log1p(arr[a]); p[f'log_candidate_{col}']=np.log1p(arr[b])
            p['anchor_ctr']=ctr[a]; p['candidate_ctr']=ctr[b]
            for bit,col in [(1,'als'),(2,'text'),(4,'graph'),(8,'title')]:p[f'from_{col}']=((src&bit)>0).astype(np.float32)
            # Label components deliberately not included as numerical features.
            p['weak_lex']=row_cos(char,a,b); p['weak_sem']=row_cos(sem,a,b)
            p['weak_label']=((p.weak_lex>=cfg.label_lex)&(p.weak_sem>=cfg.label_sem)).astype(np.int8)
            frames.append(p)
            if s%2048==0: print(f'i2i {e}/{n}',flush=True)
    pairs=pd.concat(frames,ignore_index=True)
    pairs[['a','b']]=pairs[['a','b']].astype(np.int32)
    return pairs,likes,nviews,ctr

def pair_split(pairs,seed):
    a=pairs.a.to_numpy(np.int64); b=pairs.b.to_numpy(np.int64)
    # Identical assignment for reversed pairs; deterministic unsigned mixing.
    x=np.minimum(a,b).astype(np.uint64)*np.uint64(0x9e3779b1)+np.maximum(a,b).astype(np.uint64)*np.uint64(0x85ebca77)+np.uint64(seed)
    x ^= x >> np.uint64(16); x *= np.uint64(0x45d9f3b); x ^= x >> np.uint64(16)
    return (x%100).astype(np.int8)

def fit_boost(cfg, X, y, iterations, *, group_id=None):
    """Train with GPU when available, otherwise select CPU."""
    cls=CatBoostClassifier if group_id is None else CatBoostRanker
    kwargs=dict(iterations=iterations,depth=6,learning_rate=.1,
                loss_function='Logloss' if group_id is None else 'YetiRank',
                random_seed=cfg.seed,thread_count=cfg.threads,verbose=False,
                allow_writing_files=False)
    if group_id is not None:
        kwargs.update(eval_metric='NDCG:top=10',metric_period=50)
    fit_kwargs={} if group_id is None else {'group_id':group_id}
    device='GPU' if gpu_enabled(cfg) else 'CPU'
    model=cls(**kwargs,task_type=device)
    model.fit(X,y,**fit_kwargs)
    print(f'{cls.__name__}: {device}, {len(y):,} observations',flush=True)
    return model

def train_relevance(pairs,cfg,data,n_items):
    fold=pair_split(pairs,cfg.seed); rng=np.random.default_rng(cfg.seed); y=pairs.weak_label.to_numpy()
    train=np.flatnonzero(fold<70); val=np.flatnonzero((fold>=70)&(fold<85)); test=np.flatnonzero(fold>=85)
    train=rng.choice(train,min(len(train),cfg.pair_train_cap),replace=False)
    model=fit_boost(cfg,pairs.loc[train,PAIR_FEATURES],y[train],180)
    score=model.predict_proba(pairs[PAIR_FEATURES])[:,1].astype(np.float32)
    # Tune thresholds on the validation pair split AND user validation (never test).
    thresholds=np.array([0,.001,.003,.005,.01,.02,.03,.05,.075,.1,.15,.2,.3,.4,.5,.6,.7,.8,.9])
    pairs['rel']=score; pairs['keep']=True
    coverage=threshold_candidate_report(data,PairLists(pairs,n_items),cfg,thresholds)
    results=[]
    for t in thresholds:
        pred=score[val]>=t
        results.append((float(t),f1_score(y[val],pred,zero_division=0),pred.mean(),precision_score(y[val],pred,zero_division=0)))
    grid=pd.DataFrame(results,columns=['threshold','validation_F1','keep_fraction','validation_precision']).merge(coverage,on='threshold')
    grid['feasible']=(grid.recall_M>=cfg.min_recall_retention*grid.recall_M.iloc[0]) & (grid.full_top10_fraction>=cfg.min_full_list_retention*grid.full_top10_fraction.iloc[0])
    threshold=float(grid.loc[grid.feasible].sort_values(['validation_F1','threshold'],ascending=False).iloc[0].threshold)
    pairs['rel']=score; pairs['keep']=score>=threshold
    yt=y[test]; pred=pairs.keep.to_numpy()[test]
    report=pd.Series({'train_pairs':len(train),'validation_pairs':len(val),'heldout_pairs':len(test),'threshold':threshold,'ROC_AUC':roc_auc_score(yt,score[test]),'F1':f1_score(yt,pred,zero_division=0),'related_before':yt.mean(),'related_after':yt[pred].mean() if pred.any() else 0.,'related_recall':recall_score(yt,pred,zero_division=0),'keep_fraction':pred.mean()})
    return model,pairs,report,grid

class PairLists:
    def __init__(self,pairs,n):
        self.pairs=pairs.sort_values(['a','b'],ignore_index=True)
        self.offset=np.searchsorted(self.pairs.a.to_numpy(),np.arange(n+1))
        self.b=self.pairs.b.to_numpy(); self.rel=self.pairs.rel.to_numpy(); self.keep=self.pairs.keep.to_numpy()
        self.attr=np.zeros(len(self.b),np.float32)
    def indices(self,a,filtered=True):
        z=np.arange(self.offset[a],self.offset[a+1]); return z[self.keep[z]] if filtered else z
    def rated(self,h,labels):
        for a,r in h.items():
            if r!=1:continue
            z=self.indices(a); use=np.fromiter((int(self.b[j]) in labels for j in z),dtype=bool,count=len(z)); z=z[use]
            if len(z):yield a,z,np.array([labels[int(self.b[j])] for j in z],np.int8)
    def candidates(self,h,seen,filtered=True):
        anchors=[a for a,r in h.items() if r==1]
        if not anchors:return np.empty(0,np.int32),np.empty(0,np.int64),np.empty(0,np.int64)
        z=np.concatenate([self.indices(a,filtered) for a in anchors]); b=self.b[z]
        good=~np.isin(b,np.fromiter(seen,dtype=np.int32)); z=z[good]; b=b[good]
        order=np.argsort(b,kind='stable'); z=z[order]; b=b[order]
        starts=np.flatnonzero(np.r_[True,b[1:]!=b[:-1]]) if len(b) else np.empty(0,np.int64)
        return b[starts],z,starts
    def user_features(self,h,seen,views,likes,ctr):
        ids,z,starts=self.candidates(h,seen)
        if not len(ids):return ids,np.empty((0,len(USER_FEATURES)),np.float32)
        sizes=np.diff(np.r_[starts,len(z)]); rel=self.rel[z]; attr=self.attr[z]; nlikes=sum(v==1 for v in h.values())
        X=np.column_stack([np.maximum.reduceat(rel,starts),np.add.reduceat(rel,starts)/sizes,np.maximum.reduceat(attr,starts),np.add.reduceat(attr,starts)/sizes,np.maximum.reduceat(rel*attr,starts),sizes,sizes/max(nlikes,1),np.log1p(views[ids]),ctr[ids],np.log1p(likes[ids]),np.full(len(ids),nlikes),np.full(len(ids),len(h))]).astype(np.float32)
        return ids,X

def candidate_order(ids,score,k):return ids[np.lexsort((ids,-score))[:k]]

def threshold_candidate_report(data,lists,cfg,thresholds):
    """Compute all threshold metrics in one traversal of the same validation users.

    Taking max pair relevance then thresholding gives exactly the same candidate
    IDs/order as filtering pairs first and taking max over surviving pairs.
    """
    thresholds=np.asarray(thresholds,float)
    recall=np.zeros(len(thresholds)); sizes=np.zeros_like(recall)
    full=np.zeros_like(recall); n_users=no_anchor=no_target=0
    for _,h,a,v in data:
        known=h|a; seen=known.keys()
        target={i for i,r in v.items() if r==1 and i not in seen}
        if not target:
            no_target+=1; continue
        if not any(r==1 for r in known.values()):
            no_anchor+=1
        ids,z,starts=lists.candidates(known,seen,False)
        score=np.maximum.reduceat(lists.rel[z],starts) if len(ids) else np.empty(0)
        ix=np.lexsort((ids,-score))[:cfg.M]; ids=ids[ix]; score=score[ix]
        kept=score[:,None]>=thresholds[None,:]
        hit=np.isin(ids,list(target))
        count=kept.sum(axis=0)
        recall+=(kept & hit[:,None]).sum(axis=0)/len(target)
        sizes+=count; full+=count>=cfg.K; n_users+=1
    if not n_users:
        raise ValueError('No eligible validation users')
    lengths=np.array([(lists.rel>=t).sum()/(len(lists.offset)-1) for t in thresholds])
    return pd.DataFrame(dict(threshold=thresholds,mean_i2i_length=lengths,
        mean_candidates=sizes/n_users,recall_M=recall/n_users,
        full_top10_fraction=full/n_users,users=n_users,
        no_anchor=no_anchor,no_target=no_target))

def train_attraction(data,lists,cfg):
    # User-disjoint training partitions for the pair model and the final ranker.
    rng=np.random.default_rng(cfg.seed); permutation=rng.permutation(len(data)); fit=set(permutation[:int((1-cfg.rank_train_fraction)*len(data))]); idx=[]; labels=[]
    for u,(_,h,a,_) in enumerate(data):
        if u not in fit:continue
        for _,z,y in lists.rated(h,a):idx.extend(z); labels.extend(y)
    idx=np.array(idx); y=np.array(labels); take=rng.choice(len(idx),min(len(idx),cfg.attr_train_cap),replace=False)
    # Same pair may occur for different users; keep each rated observation, not unknown items.
    feats=PAIR_FEATURES+['rel']; model=fit_boost(cfg,lists.pairs.iloc[idx[take]][feats],y[take],300); lists.attr=model.predict_proba(lists.pairs[feats])[:,1].astype(np.float32)
    return model,fit,dict(observations=len(idx),used=len(take),positive_rate=float(y[take].mean()),pair_train_users=len(fit),rank_train_users=len(data)-len(fit))

def dcg(labels,k):
    labels=np.asarray(labels)[:k]; return float(np.sum(labels/np.log2(np.arange(2,len(labels)+2))))

def evaluate_attraction(data,lists,cfg):
    scores=[]; mixed_scores=[]; n_groups=0; mixed=0; no_positive=0
    for _,h,_,v in data:
        for _,z,y in lists.rated(h,v):
            n_groups+=1
            if not y.any():no_positive+=1;continue
            ideal=dcg(np.sort(y)[::-1],cfg.K)
            row=[dcg(y[np.lexsort((lists.b[z],-s[z]))],cfg.K)/ideal for s in (lists.rel,lists.attr)]
            scores.append(row)
            if (y==0).any():
                mixed+=1; mixed_scores.append(row)
    return pd.DataFrame({'ranking':['relevance','attractiveness'],
        'NDCG@10 (positive groups)':np.mean(scores,axis=0),
        'NDCG@10 (mixed groups)':np.mean(mixed_scores,axis=0),
        'positive_groups':len(scores),'mixed_groups':mixed,
        'all_rated_groups':n_groups,'no_positive_groups':no_positive})

def train_final(data,lists,fit,views,likes,ctr,cfg):
    X=[]; y=[]; groups=[]
    for u,(_,h,a,_) in enumerate(data):
        if u in fit:continue
        ids,x=lists.user_features(h,h,views,likes,ctr); top=np.lexsort((ids,-x[:,0]))[:cfg.M]; ids=ids[top]; x=x[top]; labels=np.array([a.get(int(i),-1) for i in ids]); good=labels>=0
        if len(np.unique(labels[good]))==2:
            X.append(x[good]); y.append(labels[good]); groups.append(np.full(good.sum(),u,dtype=np.int32))
    X=np.concatenate(X); y=np.concatenate(y); groups=np.concatenate(groups)
    model=fit_boost(cfg,X,y,350,group_id=groups)
    return model,dict(rank_observations=len(y),rank_groups=len(np.unique(groups)),positive_rate=float(y.mean()))

RANK_NAMES=['Popularity','i2i relevance (before filter)','i2i relevance','i2i attractiveness','i2i + CatBoostRanker']
PERSONAL_RANK_NAMES=RANK_NAMES[2:]
BLEND_WEIGHTS=(.25,.5,.75,1.)

def rank_percentiles(ids,scores):
    order=np.lexsort((ids,-scores))
    result=np.empty(len(ids),float)
    result[order]=1-np.arange(len(ids))/max(len(ids),1)
    return result


def complete_topk(items,seen,popular,k):
    """Use the pure i2i list first. Popularity fills only missing slots."""
    result=list(map(int,items[:k])); used=set(result)|set(seen)
    needed=k-len(result)
    result.extend(islice((int(i) for i in popular if int(i) not in used),needed))
    return np.asarray(result,dtype=np.int32),len(result)-(k-needed)


def rank_user(h,seen,lists,likes,views,ctr,model,popular,cfg,blend_weight=1.,all_blends=False):
    """Build recommendations using only known interactions and fitted models."""
    raw_ids,z,starts=lists.candidates(h,seen,filtered=False)
    raw_score=np.maximum.reduceat(lists.rel[z],starts) if len(raw_ids) else np.empty(0)
    raw_short=candidate_order(raw_ids,raw_score,cfg.M)
    unfiltered=raw_short[:cfg.K]
    ids,X=lists.user_features(h,seen,views,likes,ctr)
    top=np.lexsort((ids,-X[:,0]))[:cfg.M]; ids=ids[top]; X=X[top]
    pop=np.fromiter(islice((i for i in popular if i not in seen),cfg.K),dtype=np.int32)
    rel=candidate_order(ids,X[:,0],cfg.K); attr=candidate_order(ids,X[:,2],cfg.K)
    pred=np.asarray(model.predict(X)).ravel() if len(ids) else np.empty(0)
    rank_pct=rank_percentiles(ids,pred)
    attr_pct=rank_percentiles(ids,X[:,2])
    def blended(w):
        return candidate_order(ids,w*rank_pct+(1-w)*attr_pct,cfg.K)
    raw_recs=dict(zip(RANK_NAMES,(pop,unfiltered,rel,attr,blended(blend_weight))))
    if all_blends:
        raw_recs.update({f'blend {w:g}':blended(w) for w in BLEND_WEIGHTS})
    recs={}; fallback={}
    for name,items in raw_recs.items():
        recs[name],fallback[name]=complete_topk(items,seen,popular,cfg.K)
    return recs,ids,raw_short,fallback

def ranking_table(sums):
    return pd.DataFrame([dict(model=k,**{'NDCG@10':np.mean(v,axis=0)[0],'Recall@10':np.mean(v,axis=0)[1],'mean_top10_length':np.mean(v,axis=0)[2],'users':len(v)}) for k,v in sums.items()])

def accumulate(sums,recs,target,cfg):
    ideal=dcg(np.ones(min(len(target),cfg.K)),cfg.K)
    for name,items in recs.items():
        hit=np.array([i in target for i in items]); sums[name].append((dcg(hit,cfg.K)/ideal,hit.sum()/len(target),len(items)))

def evaluate_validation(data,lists,likes,views,ctr,model,cfg):
    popular=np.lexsort((np.arange(len(likes)),-likes)); sums={k:[] for k in RANK_NAMES+ [f'blend {w:g}' for w in BLEND_WEIGHTS]}
    for _,h,a,v in data:
        seen=h.keys()|a.keys(); target={i for i,r in v.items() if r==1 and i not in seen}
        if not target:continue
        recs,_,_,_=rank_user(h|a,seen,lists,likes,views,ctr,model,popular,cfg,all_blends=True)
        accumulate(sums,recs,target,cfg)
    table=ranking_table(sums)
    candidates=table[table.model.str.startswith('blend ')]
    weight=float(candidates.loc[candidates['NDCG@10'].idxmax(),'model'].split()[-1])
    return table, weight

def evaluate_test(splits,data,lookup,lists,likes,views,ctr,model,cfg,blend_weight):
    popular=np.lexsort((np.arange(len(likes)),-likes)); sums={k:[] for k in RANK_NAMES}; excluded=Counter(); examples=[]; total_pos=0; eligible_pos=0; eligible_users=0; candidate_hits=[]; candidate_hits_raw=[]; recommendations={}; fallback_counts=Counter(); fallback_users=Counter()
    for (uid,raw_h,raw_a,raw_v,test),(_,h,a,v) in zip(splits,data):
        all_seen=raw_h.keys()|raw_a.keys()|raw_v.keys(); seen={lookup[i] for i in all_seen if i in lookup}
        known=h|a|v
        if not any(r==1 for r in known.values()):
            excluded['users_no_anchor_included']+=1
        recs,ids,raw_ids,fallback=rank_user(known,seen,lists,likes,views,ctr,model,popular,cfg,blend_weight)
        recommendations[uid]=recs[RANK_NAMES[-1]].tolist()
        fallback_counts.update(fallback)
        fallback_users.update({k:int(v>0) for k,v in fallback.items()})
        # Target access begins here, after recommendation generation.
        pos={i for i,r in test.items() if r==1}; total_pos+=len(pos)
        excluded['all_test_interactions']+=len(test)
        excluded['test_interactions_in_catalog']+=sum(i in lookup for i in test)
        excluded['targets_outside_catalog']+=sum(i not in lookup for i in pos)
        excluded['targets_already_seen']+=sum(i in lookup and i in all_seen for i in pos)
        target={lookup[i] for i in pos if i in lookup and i not in all_seen}
        if not target:excluded['users_no_eligible_target']+=1;continue
        eligible_pos+=len(target); eligible_users+=1; candidate_hits.append(len(target&set(ids))/len(target))
        candidate_hits_raw.append(len(target&set(raw_ids))/len(target))
        accumulate(sums,recs,target,cfg)
        if len(examples)<5 and len(ids)>=10:examples.append(tuple(recs[k] for k in PERSONAL_RANK_NAMES))
    table=ranking_table(sums)
    audit=dict(excluded,all_test_positive=total_pos,eligible_test_positive=eligible_pos,eligible_users=eligible_users,selected_users=len(data),candidate_recall_M=float(np.mean(candidate_hits)),candidate_recall_M_before=float(np.mean(candidate_hits_raw)))
    fallback_table=pd.DataFrame({'model':RANK_NAMES,'users_with_fallback':[fallback_users[k] for k in RANK_NAMES],'fallback_slots':[fallback_counts[k] for k in RANK_NAMES]})
    return table,audit,examples,recommendations,fallback_table
