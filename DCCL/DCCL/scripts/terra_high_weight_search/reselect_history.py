"""Auxiliary 300-step selection of untouched 5000-update Terra histories."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'terra_high_weight_search'))
from run import ORIGINAL, ROOT, p

def main():
    expected=[*range(0,5000,300),4999]
    fold_rows=[]
    mean_rows=[]
    for number in range(6):
        case=f'T{number}'
        historical=ORIGINAL/'TerraIncognita/trials'/case
        original=p.read_json(historical/'result.json')
        folds=[]
        for previous in original['folds']:
            rows=p.read_rows(Path(previous['log']))
            eligible=[row for row in rows if row['step'] in expected]
            assert [row['step'] for row in eligible]==expected
            best=max(eligible,key=lambda row:row['train_out'])
            fold=dict(previous,selected_step=best['step'],source_val=best['train_out'],
                      iid=best['test_in'],test_in=best['test_in'],test_out=best['test_out'],
                      auxiliary_reselection=True,eligible_steps=expected,
                      original_selected_step=previous['selected_step'],
                      losses={k:v for k,v in best.items() if k.startswith(('loss_','weighted_','weight_'))},
                      original_loss_breakdown=previous.get('loss_breakdown'),
                      loss_breakdown=None)
            folds.append(fold)
            fold_rows.append(dict(case=case,domain=fold['domain'],seed=fold['seed'],
                selected_step=fold['selected_step'],original_selected_step=previous['selected_step'],
                source_val=fold['source_val'],iid=fold['iid'],test_in=fold['test_in'],
                test_out=fold['test_out'],actual_updates=5000,original_check=100,
                auxiliary_selection_check=300,final_available_step=4999))
        result=p.summarize(folds)
        result.update(auxiliary_reselection=True,actual_updates=5000,original_check=100,
                      selection_steps=expected,cosine_t_max=5000)
        destination=ROOT/'historical_check300'/case
        destination.mkdir(parents=True,exist_ok=True)
        p.write_json(destination/'result.json',result)
        cfg=p.read_json(historical/'config.json')
        p.write_json(destination/'config.json',cfg)
        mean_rows.append(dict(case=case,s_weight=cfg['cipt_s_uniform_weight'],
             condcov_weight=cfg['cipt_condcov_weight'],
             **{key:result[key] for key in ('source_val','iid','test_in','test_out')},
             actual_updates=5000,original_check=100,auxiliary_selection_check=300,
             cosine_t_max=5000,final_available_step=4999))
    p.write_csv(ROOT/'historical_check300_summary.csv',mean_rows,list(mean_rows[0]))
    p.write_csv(ROOT/'historical_check300_folds.csv',fold_rows,list(fold_rows[0]))
    p.write_json(ROOT/'historical_check300_audit.json',dict(
         auxiliary_only=True,original_logs_untouched=True,folds=24,
         historical_updates=5000,new_updates=5001,historical_cosine_t_max=5000,new_cosine_t_max=5001,
         historical_final_step=4999,new_final_step=5000,eligible_historical_steps=expected,
         selection='earliest checkpoint maximizing source_val among the eligible historical checkpoints',
         limitation='Changing checkpoint selection cannot reproduce the extra Adam update or the new cosine trajectory.'))

if __name__=='__main__':
    main()
