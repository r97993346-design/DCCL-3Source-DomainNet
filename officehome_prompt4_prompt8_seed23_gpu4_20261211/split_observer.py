import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from domainbed import trainer

def install(path):
    original=trainer.get_dataset
    args=sys.argv.copy()
    ds=args[args.index("--dataset")+1]
    trial=args[args.index("--trial_seed")+1]
    reference=Path(__file__).resolve().parent/ds/f"split_membership_seed_{trial}.json"
    def audited(*a,**kw):
        dataset, ins, outs=original(*a,**kw)
        recorded=[]
        for i,name in enumerate(dataset.environments):
            inside=ins[i][0]
            outside=outs[i][0]
            item=dict(index=i,domain=name)
            for tag,obj in (("in",inside),("out",outside)):
                keys=np.asarray(sorted(obj.keys),dtype="<i8")
                item[tag]=dict(count=len(keys),sha256=hashlib.sha256(keys.tobytes()).hexdigest())
            recorded.append(item)
        if reference.exists():
            assert json.loads(reference.read_text())==recorded, "data split changed under the same dataset and trial seed"
        else:
            reference.write_text(json.dumps(recorded,indent=2)+"\n")
        Path(path).write_text(json.dumps(recorded,indent=2)+"\n")
        return dataset,ins,outs
    trainer.get_dataset=audited
