import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from model import generate,fit,curve,window_from_curve,evaluate,FEATURES

@pytest.fixture(scope='module')
def experiment():
    train,y,groups=generate();test,truth,test_groups=generate(100,10041)
    return fit(train,y),train,y,groups,test,truth,test_groups


def test_card_separation_and_reproducible_data():
    a,y,g=generate();b,t,h=generate(100,10041)
    assert len(a)==1200 and g.nunique()==300 and len(b)==400 and h.nunique()==100
    assert set(g).isdisjoint(h) and set(a.index).isdisjoint(b.index)
    assert g.value_counts().eq(4).all() and h.value_counts().eq(4).all()
    repeat,ry,rg=generate();pd.testing.assert_frame_equal(a,repeat);pd.testing.assert_series_equal(y,ry);pd.testing.assert_series_equal(g,rg)


def test_train_only_fitting(monkeypatch):
    train,y,_=generate();test,truth,groups=generate(100,10041)
    calls=[];original=HistGradientBoostingClassifier.fit
    def spy(self,x,target,*args,**kwargs):
        calls.append((x.copy(),target.copy()));return original(self,x,target,*args,**kwargs)
    monkeypatch.setattr(HistGradientBoostingClassifier,'fit',spy)
    m=fit(train,y)
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0][0],train.to_numpy());np.testing.assert_array_equal(calls[0][1],y.to_numpy())
    assert m.baseline==y.mean() and m.classifier.early_stopping is False
    curve(m);evaluate(m,test,truth,groups)
    assert len(calls)==1


def test_three_monotone_directions_and_bounds(experiment):
    m,*_=experiment
    for difficulty in [0,.5,1]:
        for practices in [0,5,10]:
            c=curve(m,difficulty,practices)
            assert c.shape==(120,4) and np.isfinite(c.synthetic_score).all()
            assert c.synthetic_score.between(0,1).all() and (np.diff(c.synthetic_score)<=1e-10).all()
    for delay in [.25,10,30]:
        d=pd.DataFrame({'delay_days':delay,'difficulty':np.linspace(0,1,30),'practice_count':5})
        assert (np.diff(m.predict(d))<=1e-10).all()
        p=pd.DataFrame({'delay_days':delay,'difficulty':.5,'practice_count':np.arange(11)})
        assert (np.diff(m.predict(p))>=-1e-10).all()


def test_window_hand_boundaries():
    c=pd.DataFrame({'delay_days':[.25,.5,.75,1.],'difficulty':.5,'practice_count':5,'synthetic_score':[.9,.8,.6,.4]})
    assert window_from_curve(c,.8)=={'last_grid_day':.5,'status':'crossed'}
    assert window_from_curve(c,.95)=={'last_grid_day':None,'status':'not_reached'}
    assert window_from_curve(c,.3)=={'last_grid_day':1.,'status':'range_limit'}
    with pytest.raises(ValueError):window_from_curve(c,1)
    c.loc[2,'synthetic_score']=.99
    with pytest.raises(ValueError):window_from_curve(c,.7)


def test_metrics_from_audit(experiment):
    m,_,_,_,test,truth,groups=experiment
    summary,audit=evaluate(m,test,truth,groups)
    for name,column in [('Monotone boosting','synthetic_score'),('Training prevalence','baseline_score')]:
        p=audit[column].to_numpy();y=audit.recalled.to_numpy();row=summary.set_index('method').loc[name]
        assert row.brier_score==np.mean((p-y)**2)
        safe=np.clip(p,1e-12,1-1e-12)
        assert row.log_loss==pytest.approx(-np.mean(np.where(y==1,np.log(safe),np.log(1-safe))))
        assert row.accuracy_at_05==np.mean((p>=.5)==y)
    assert len(audit)==400 and audit.card_id.nunique()==100


def test_model_repeatability_and_ids_not_features(experiment):
    m,train,y,_,test,_,_=experiment;other=fit(train,y)
    np.testing.assert_allclose(m.predict(test),other.predict(test))
    np.testing.assert_allclose(m.predict(test),m.predict(test.set_axis([f'changed{i}' for i in range(400)])))
    assert m.classifier.n_iter_==100


@pytest.mark.parametrize('kind',['nan','delay','difficulty','fractional_count','columns','alignment','one_class'])
def test_invalid_input(kind):
    a,y,_=generate(10)
    if kind=='nan':a.iloc[0,0]=np.nan
    if kind=='delay':a.iloc[0,0]=0
    if kind=='difficulty':a.iloc[0,1]=2
    if kind=='fractional_count':a['practice_count']=a.practice_count.astype(float);a.iloc[0,2]=.5
    if kind=='columns':a=a[FEATURES[::-1]]
    if kind=='alignment':y=y.iloc[::-1]
    if kind=='one_class':y.iloc[:]=0
    with pytest.raises(ValueError):fit(a,y)
