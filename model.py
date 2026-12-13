"""A monotone recall-score model trained solely on invented card observations."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

FEATURES=['delay_days','difficulty','practice_count']


def values(frame):
    if not isinstance(frame,pd.DataFrame) or list(frame.columns)!=FEATURES:
        raise ValueError('Expected delay_days, difficulty, practice_count in order')
    x=frame.to_numpy(dtype=float)
    if not 1<=len(x)<=5000 or not np.isfinite(x).all():raise ValueError('Use 1–5000 finite rows')
    if ((x[:,0]<.25)|(x[:,0]>30)|(x[:,1]<0)|(x[:,1]>1)|(x[:,2]<0)|(x[:,2]>10)|(x[:,2]!=np.floor(x[:,2]))).any():
        raise ValueError('Delay: 0.25–30 days; difficulty: 0–1; integer practice count: 0–10')
    return x


def generate(cards=300,seed=41):
    if not isinstance(cards,int) or not 10<=cards<=500:raise ValueError('Use 10–500 fictional cards')
    rng=np.random.default_rng(seed);n=cards*4
    delay=rng.uniform(.25,30,n);difficulty=np.repeat(rng.uniform(0,1,cards),4)
    practice=rng.integers(0,11,n);card_offset=np.repeat(rng.normal(0,.4,cards),4)
    logits=1.7-1.2*np.log1p(delay)-1.8*difficulty+.45*practice+card_offset
    probabilities=1/(1+np.exp(-logits));recall=rng.binomial(1,probabilities)
    ids=[f's{seed}_{i}' for i in range(n)]
    features=pd.DataFrame({'delay_days':delay,'difficulty':difficulty,'practice_count':practice},index=ids)
    truth=pd.Series(recall,index=ids,name='recalled')
    groups=pd.Series([f's{seed}_card{i//4}' for i in range(n)],index=ids,name='card_id')
    return features,truth,groups


@dataclass
class RecallWindow:
    classifier: HistGradientBoostingClassifier
    baseline: float

    def predict(self,features):
        x=values(features)
        with threadpool_limits(limits=2):
            return self.classifier.predict_proba(x)[:,list(self.classifier.classes_).index(1)]


def fit(features,truth):
    x=values(features)
    if not isinstance(truth,pd.Series) or not truth.index.equals(features.index) or set(truth.unique())!={0,1} or len(x)<40:
        raise ValueError('Use at least 40 aligned binary outcomes with both classes')
    clf=HistGradientBoostingClassifier(loss='log_loss',max_iter=100,learning_rate=.07,
                                      max_leaf_nodes=7,l2_regularization=1.,
                                      monotonic_cst=[-1,-1,1],early_stopping=False,random_state=41)
    with threadpool_limits(limits=2):clf.fit(x,truth.to_numpy())
    return RecallWindow(clf,float(truth.mean()))


def curve(model,difficulty=.5,practice_count=5):
    delays=np.arange(1,121)/4
    frame=pd.DataFrame({'delay_days':delays,'difficulty':difficulty,'practice_count':practice_count})
    frame['synthetic_score']=model.predict(frame)
    return frame


def window_from_curve(frame,target=.7):
    if not np.isfinite(target) or not 0<target<1:raise ValueError('Target must be between zero and one')
    if list(frame.columns)!=FEATURES+['synthetic_score']:raise ValueError('Use the generated curve schema')
    values(frame[FEATURES]);score=frame.synthetic_score.to_numpy()
    if not np.isfinite(score).all() or ((score<0)|(score>1)).any() or (np.diff(score)>1e-10).any() or not (np.diff(frame.delay_days)>0).all():
        raise ValueError('Use an ordered curve of nonincreasing finite probabilities')
    eligible=np.flatnonzero(score>=target)
    if not len(eligible):return {'last_grid_day':None,'status':'not_reached'}
    last=int(eligible[-1])
    return {'last_grid_day':float(frame.delay_days.iloc[last]),'status':'range_limit' if last==len(frame)-1 else 'crossed'}


def evaluate(model,features,truth,groups):
    if not isinstance(truth,pd.Series) or not truth.index.equals(features.index) or not truth.isin([0,1]).all():raise ValueError('Align binary test outcomes')
    if not isinstance(groups,pd.Series) or not groups.index.equals(features.index):raise ValueError('Align card IDs')
    p=model.predict(features);y=truth.to_numpy();rows=[]
    for name,prob in [('Monotone boosting',p),('Training prevalence',np.full(len(y),model.baseline))]:
        safe=np.clip(prob,1e-12,1-1e-12)
        rows.append({'method':name,'brier_score':float(np.mean((prob-y)**2)),
                     'log_loss':float(-np.mean(y*np.log(safe)+(1-y)*np.log(1-safe))),
                     'accuracy_at_05':float(np.mean((prob>=.5)==y))})
    audit=features.join(truth).join(groups).assign(synthetic_score=p,baseline_score=model.baseline)
    return pd.DataFrame(rows),audit
