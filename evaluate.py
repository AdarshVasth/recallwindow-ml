import json
from pathlib import Path
from model import generate,fit,evaluate,curve

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    train,y,groups=generate();test,truth,test_groups=generate(100,10041)
    model=fit(train,y);summary,audit=evaluate(model,test,truth,test_groups)
    train.join(y).join(groups).to_csv(out/'synthetic_training.csv',index_label='observation_id',float_format='%.8f')
    audit.to_csv(out/'test_audit.csv',index_label='observation_id',float_format='%.8f')
    curve(model).to_csv(out/'example_curve.csv',index=False,float_format='%.8f')
    result={'training_cards':300,'training_rows':1200,'test_cards':100,'test_rows':400,'training_seed':41,'test_seed':10041,'results':summary.to_dict('records')}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
