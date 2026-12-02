import bootstrap
import hashlib
import json
from pathlib import Path
from torchvision.datasets import ImageFolder
from domainbed.lib.misc import seed_hash

OUT=Path('/root/autodl-tmp/outputs/pego_official_trial1_20261202')
MANIFESTS=OUT/'manifests'
REFERENCE=Path('/root/autodl-tmp/outputs/dpl_eq6_vlcs_first_trial1_20261202/manifests')
DATA=Path('/root/autodl-tmp/datasets')
DATASETS=dict(PACS='PACS',VLCS='VLCS',OfficeHome='office_home',TerraIncognita='terra_incognita_fixed')

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def main():
    report=[]
    for name,subdir in DATASETS.items():
        for fold in range(4):
            original=json.loads((REFERENCE/f'{name}_env{fold}.json').read_text())
            assert original['trial_seed']==1 and original['target']==fold
            seed=seed_hash(name,'PEGO',[fold],0,1)
            assert original['training_seed']==seed_hash(name,'DPLCLIP',[fold],0,1)
            for domain in original['domains']:
                root=DATA/subdir/domain['name']
                dataset=ImageFolder(root)
                digest=hashlib.sha256()
                for path,label in dataset.samples:
                    digest.update(f"{Path(path).relative_to(root).as_posix()}\t{label}\n".encode())
                assert digest.hexdigest()==domain['sample_sha256'], (name,fold,domain['name'])
                assert len(dataset)==domain['count'] and dataset.classes==domain['classes']
                assert set(domain['in_keys']).isdisjoint(domain['out_keys'])
                assert sorted(domain['in_keys']+domain['out_keys'])==list(range(len(dataset)))
                assert len(domain['out_keys'])==int(.2*len(dataset))
                domain['root']=str(root)
            original.update(training_seed=seed,hash_arguments=[name,'PEGO',[fold],0,1],
               reference_algorithm='DPLCLIP',sample_level_match=True)
            atomic(MANIFESTS/f'{name}_env{fold}.json',original)
            report.append(dict(dataset=name,target=fold,domain=original['domains'][fold]['name'],
              training_seed=seed,cipt_seed=seed_hash(name,'CIPTDCCL',[fold],0,1),
              dpl_seed=seed_hash(name,'DPLCLIP',[fold],0,1),sample_level_match=True))
    atomic(OUT/'seed_and_split_audit.json',dict(hash_function='MD5(str((dataset,algorithm,[target],hparams_seed,trial_seed))) mod 2**31',
       algorithm_token='PEGO',hparams_seed=0,trial_seed=1,folds=report,
       split_source=str(REFERENCE),splits_loaded_from_existing_indices=True))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
