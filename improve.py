"""Проверка добавочной модели с плавными эффектами признаков."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

from solve import ROOT, KEYS, load, dcg, normalized_scores, fit_predict


def design(train, other):
    """Линейная интерполяция по квантилям и взаимодействия укрупнённых интервалов."""
    values = pd.concat([train, other], ignore_index=True)
    parts, bins = [], {}
    row = np.arange(len(values))
    for col in values:
        v = values[col].to_numpy()
        if col in ("category", "location_id"):
            levels = np.unique(train[col].dropna())
            idx = pd.Index(levels).get_indexer(v) + 1
            parts.append(sparse.csr_matrix((np.ones(len(row)), (row, idx)), shape=(len(row), len(levels)+1)))
            if col == "category":
                bins[col] = idx
            continue
        observed = train[col].dropna()
        if observed.nunique() < 2:
            continue
        edges = np.unique(np.quantile(observed, np.linspace(0, 1, 21)))
        pos = np.interp(v, edges, np.arange(len(edges)))
        pos = np.nan_to_num(pos, nan=len(edges))
        left = pos.astype(np.int32)
        frac = pos - left
        matrix = sparse.coo_matrix((np.r_[1-frac, frac], (np.tile(row, 2), np.r_[left, left+1])),
                                   shape=(len(row), len(edges)+2)).tocsr()
        matrix.eliminate_zeros()
        parts.append(matrix.astype('float32'))
        bins[col] = np.where(np.isnan(v), 0, 1+(4*pos/max(1,len(edges)-1)).astype(int))
    for a in ('pctr_rank','category','stem_match','group_size','price_rank','user_history_present'):
        for b in ('pctr','char_match','pctr_spread','item_age_days','price_vs_user_logcat_median_7d',
                  'title_chars','user_item_views_7d'):
            if a not in bins or b not in bins:
                continue
            idx = bins[a] * 8 + bins[b]
            parts.append(sparse.csr_matrix((np.ones(len(row),dtype='float32'), (row, idx))))
    matrix = sparse.hstack(parts, format='csr',dtype='float32')
    return matrix[:len(train)], matrix[len(train):]


def predict_gam(keys, x, other):
    matrix, predict = design(x, other)
    sizes = keys.groupby('search_id',sort=False).size().to_numpy()
    starts = np.r_[0,sizes.cumsum()[:-1]]
    gain = keys.target.to_numpy()/keys.search_id.map(dcg(keys,keys.target)).to_numpy()
    total = np.add.reduceat(gain, starts)
    penalty = 8.0

    def objective(w):
        logits = matrix @ w.astype('float32')
        maxima = np.maximum.reduceat(logits,starts)
        exp = np.exp(logits - np.repeat(maxima,sizes))
        sums = np.add.reduceat(exp,starts)
        residual = exp*np.repeat(total/sums,sizes)-gain
        value = total @ (np.log(sums)+maxima) - gain @ logits
        grad = matrix.T @ residual.astype('float32')
        return value + penalty*(w@w)/2, grad + penalty*w

    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter':90})
    return predict @ result.x.astype('float32')


def main():
    keys,x,_ = load('train',with_words=False)
    train = keys.day < 3
    val = keys[~train]
    print('Reproducing baseline',flush=True)
    base = np.mean([normalized_scores(val,fit_predict(keys[train],x[train],x[~train],kind,360))
                    for kind in ('point','list')],axis=0)
    gam = normalized_scores(val,predict_gam(keys[train],x[train],x[~train]))
    ideal = dcg(val,val.target)
    days = val.groupby('search_id').day.first()
    baseline = dcg(val,base)/ideal
    candidate = dcg(val,0.5*base+0.5*gam)/ideal
    delta = candidate-baseline
    print('Baseline, additive model, 50/50:', baseline.mean(), (dcg(val,gam)/ideal).mean(),candidate.mean())
    print('Daily paired gain:',delta.groupby(days).mean().to_dict(),'SE:',delta.sem(),flush=True)
    if not (delta.groupby(days).mean()>0).all():
        return
    test,test_x,_ = load('test',with_words=False)
    gam = normalized_scores(test,predict_gam(keys,x,test_x))
    accepted = pd.read_csv(ROOT/'submission.csv',dtype={key:str for key in KEYS})
    pred = test[KEYS].merge(accepted,on=KEYS,how='left',validate='one_to_one')
    pred['score'] = (pred.score.to_numpy()+gam)/2
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder)
        pred.to_csv(temp/'scores.csv',index=False,float_format='%.12g')
        subprocess.run([sys.executable,str(ROOT/'pack_submission.py'),str(temp/'scores.csv'),'--candidates',
                        str(ROOT/'test.csv.gz'),'--output',str(temp/'packed.txt')],check=True)
        (temp/'packed.txt').replace(ROOT/'submission-v2-top10.txt')


if __name__ == '__main__':
    main()
