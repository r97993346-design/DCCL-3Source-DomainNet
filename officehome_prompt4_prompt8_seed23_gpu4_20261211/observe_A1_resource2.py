from queue_resource_runtime import effective_config_path
import json
import os
import sys
from pathlib import Path

code = Path.cwd()
folder = code / "scripts/pacs_extended"
sys.path[:0] = [str(code), str(folder)]
import gradient_observer as observer
from itertools import combinations
from domainbed.algorithms.cipt_entropy_selector import EntropyPromptSelector

source = (folder / "gradient_observer.py").read_text()
old = "    layout = {"
assert source.count(old) == 1
source = source.replace(old, """    s_path = {id(tensor) for tensor in model.causal_decomposition.spurious_adapter.parameters()}
    layout = {
        "S_path_parameters": tuple(i for i, (_, tensor) in enumerate(named, 2) if id(tensor) in s_path),""")
exec(compile(source, observer.__file__, "exec"), observer.__dict__)
observer.PAIRS = tuple(dict.fromkeys((*observer.PAIRS, *combinations(("e_cls","s_uniform","condcov","rd","mcc"), 2))))
original = EntropyPromptSelector.forward
calls = 0
entropy_file = Path(sys.argv[1]).with_name("entropy_indices.jsonl")
from split_observer import install
install(entropy_file.with_name("split_audit.json"))
def audited(self, *args, **kwargs):
    global calls
    indexes, stats = original(self, *args, **kwargs)
    if calls % 100 == 0 or calls == 5000:
        assert indexes.shape[1] == 40
        with entropy_file.open("a") as out:
            out.write(json.dumps({"call":calls,"indices":indexes.tolist(),
                                  "stats":{k:float(v) for k,v in stats.items()}}) + "\n")
    calls += 1
    return indexes, stats
EntropyPromptSelector.forward = audited
original_instrument = folder / "instrument.py"
source = original_instrument.read_text().replace('os.environ["CUDA_VISIBLE_DEVICES"].lower()', 'os.environ["GPU4_UUID"].lower()')
if os.environ.get("LGG_PROTOCOL_SMOKE") == "1":
    source = source.replace("updates = 5001", "updates = 1")
exec(compile(source, str(original_instrument), "exec"),
     {"__name__":"__main__", "__file__":str(original_instrument)})
