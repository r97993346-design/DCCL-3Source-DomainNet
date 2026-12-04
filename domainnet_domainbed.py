import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torchvision
from torchvision.datasets import ImageFolder

CODE = Path(__file__).resolve().parent
RUN = CODE.parent
HOME = Path("/home/ai/lgg")
CIPT = HOME / "results/four_datasets_rd_mcc_20261204/code/DCCL/DCCL"
OLD = HOME / "results/domainnet_3to1_erm_pego_trial1_20261203_9tZIB6"
CIPT_PIN = "334240aea0513c24e2bfbd6f8736493f1f0407a1"
ALGORITHM_PIN = "6266ccbc567fd686d2e1a8ea5f12e5043fcda57e"
DEPS = HOME / "projects/autodl/pego_official_trial1_20261202/reproduction/deps"
DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
SOURCES = (0, 2, 5)
ACTIVE = (0, 2, 4, 5)
REAL = 4
SEED_INPUT = ("DomainNet", [REAL], 0, 1)
STEPS = 15000
CHECK = 1000
WORKERS = 8
BATCH = 32
DIAGNOSTIC_UPDATES = 8
SPLIT_HP = dict(data_augmentation=True, val_augment=False, class_balanced=False,
                label_ratio=1.0, sample_d=False, mix=False)
sys.path[:] = [item for item in sys.path if Path(item).resolve() != CODE]
sys.path[:0] = [str(CIPT), str(DEPS)]
from domainbed.datasets import get_dataset
from domainbed.evaluator import Evaluator
from domainbed.lib.fast_data_loader import InfiniteDataLoader
from domainbed.lib.misc import seed_hash
from domainbed.lib.query import Q
from domainbed.trainer import loader_generator, preserve_training_rng, reset_training_rng

SEED = seed_hash(*SEED_INPUT)


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def git_head(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def split_data():
    if git_head(CIPT) != CIPT_PIN:
        raise RuntimeError("The verified DomainBed code revision changed")
    args = SimpleNamespace(dataset="DomainNet", data_dir=HOME / "datasets",
                           source_envs=None, target_env=None, trial_seed=1,
                           holdout_fraction=0.2)
    # During native split construction only, __getitem__ is used solely for its
    # label. Read the same ImageFolder label without decoding unused image bytes.
    with patch.object(ImageFolder, "__getitem__", lambda folder, i: (None, folder.samples[i][1])):
        dataset, in_splits, out_splits = get_dataset([REAL], args, SPLIT_HP)
    assert dataset.environments == DOMAINS and dataset.num_classes == 345
    assert all(domain.class_to_idx == dataset[REAL].class_to_idx for domain in dataset)
    return dataset, in_splits, out_splits


def split_arrays(in_splits, out_splits):
    return {f"{DOMAINS[i]}_{part}": np.asarray(splits[i][0].keys, dtype="<i8")
            for part, splits in (("in", in_splits), ("out", out_splits)) for i in ACTIVE}


def sample_digest(folder):
    sha = hashlib.sha256()
    for filename, target in folder.samples:
        relative = Path(filename).relative_to(folder.root).as_posix()
        sha.update(f"{relative}\t{target}\n".encode())
    return sha.hexdigest()


class ObservedSplit(torch.utils.data.Dataset):
    def __init__(self, split):
        self.split = split

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        return dict(self.split[i], sample_index=self.split.keys[i])


def training_batches(in_splits):
    loaders = []
    for env in SOURCES:
        split, weights = in_splits[env]
        assert split.env_id == env and weights is None
        loaders.append(InfiniteDataLoader(
            ObservedSplit(split), weights, BATCH, WORKERS,
            generator=loader_generator(SEED, "train", env),
        ))
    return zip(*loaders)


def observed_indices(batches, in_splits):
    for env, batch in zip(SOURCES, batches):
        assert len(batch["y"]) == BATCH and batch["d"].tolist() == [env] * BATCH
        assert batch["x"].shape == (BATCH, 3, 224, 224)
    return {DOMAINS[env]: batch["sample_index"].tolist() for env, batch in zip(SOURCES, batches)}


def best_record(records):
    return Q(records).argmax("train_out")


def prepare():
    dataset, in_splits, out_splits = split_data()
    arrays = split_arrays(in_splits, out_splits)
    old = json.loads((OLD / "protocol.json").read_text())
    old_audit = {}
    domains = {}
    with np.load(OLD / "splits.npz", allow_pickle=False) as prior:
        for env in ACTIVE:
            name = DOMAINS[env]
            tr, va = arrays[name + "_in"], arrays[name + "_out"]
            assert len(va) == int(len(dataset[env]) * 0.2)
            assert np.array_equal(np.sort(np.concatenate((tr, va))), np.arange(len(dataset[env])))
            sample_sha = sample_digest(dataset[env])
            old_domain = old["target"] if env == REAL else old["sources"][name]
            domains[name] = {
                "original_id": env, "in": len(tr), "out": len(va), "sample_sha256": sample_sha,
                "split_hash_input": [1, env], "split_seed": seed_hash(1, env),
                "in_sha256_little_endian_int64": hashlib.sha256(tr.tobytes()).hexdigest(),
                "out_sha256_little_endian_int64": hashlib.sha256(va.tobytes()).hexdigest(),
            }
            audit = {"same_image_index": sample_sha == old_domain["sample_sha256"],
                     "same_class_order": dataset[env].classes == old["classes"]}
            old_audit[name] = audit
            if env != REAL:
                old_tr, old_va = prior[name + "_train"], prior[name + "_val"]
                audit.update(in_membership=np.array_equal(np.sort(old_tr), np.sort(tr)),
                             in_order=np.array_equal(old_tr, tr),
                             out_membership=np.array_equal(np.sort(old_va), np.sort(va)),
                             out_order=np.array_equal(old_va, va),
                             old_loader_seed=old_domain["training_loader_seed"])
            else:
                audit["old_has_target_split"] = any(name in key for key in prior.files)
    np.savez_compressed(RUN / "splits.npz", **arrays)
    protocol = {
        "protocol_commit": CIPT_PIN, "algorithm_commit": ALGORITHM_PIN,
        "domains": domains, "old_audit": old_audit,
        "old_artifacts_sha256": digest(OLD / "splits.npz"), "sha256": digest(RUN / "splits.npz"),
        "holdout_fraction": 0.2, "class_names": dataset[REAL].classes,
        "training_seed_hash_input": SEED_INPUT, "training_seed": SEED,
        "train_loader_hash_inputs": {DOMAINS[i]: [SEED, "DPLCLIP", "train", i] for i in SOURCES},
        "train_loader_seeds": {DOMAINS[i]: seed_hash(SEED, "DPLCLIP", "train", i) for i in SOURCES},
        "eval_loader_seeds": {f"env{i}_{part}": seed_hash(SEED, "DPLCLIP", "eval", offset+i)
                              for part, offset in (("in", 0), ("out", 6)) for i in ACTIVE},
        "source_ids": SOURCES, "target_id": REAL, "excluded_ids": [1, 3],
        "train_transforms": repr(in_splits[0][0].transforms["x"]),
        "eval_transforms": repr(out_splits[REAL][0].transforms["x"]),
        "workers_per_loader": WORKERS, "steps": STEPS, "check": CHECK,
        "checkpoint_convention": "zero-based native DomainBed step and completed update count",
        "iid": "test_in at maximum train_out, earliest tied record",
    }
    assert best_record([{"step": 0, "train_out": 0.5, "test_in": 0.1},
                        {"step": 1, "train_out": 0.5, "test_in": 0.9}])["step"] == 0
    sample_sequence = []
    for _ in range(2):
        iterator = training_batches(in_splits)
        observed = [observed_indices(next(iterator), in_splits) for _ in range(DIAGNOSTIC_UPDATES)]
        del iterator
        sample_sequence.append(observed)
    assert sample_sequence[0] == sample_sequence[1]
    write_json(RUN / "sampling_reference.json", {"updates": sample_sequence[0]})
    write_json(RUN / "protocol.json", protocol)
    print(json.dumps({"training_seed": SEED, "old_audit": old_audit, "domains": domains}), flush=True)


def make_model(method):
    # Keep the verified protocol modules above bound while importing the two
    # untouched method implementations from their separate DomainBed tree.
    native = {name: mod for name, mod in sys.modules.copy().items()
              if name == "domainbed" or name.startswith("domainbed.")}
    for name in native:
        del sys.modules[name]
    sys.path[:0] = [str(CODE), str(DEPS)]
    try:
        import clip
        from sconf import Config
        from domainbed.algorithms import get_algorithm_class
        from domainbed.hparams_registry import default_hparams
        from domainbed.networks import backbones

        with (CODE / "config.yaml").open() as stream:
            hp = Config(stream, default=default_hparams(method, "DomainNet"))
        if method == "PEGO":
            hp.argv_update(["--model", "clip_vit-b16_lora", "--ld", "0.001",
                            "--peft_hp", "4", "--lora_nums", "4", "--lr", "0.0005"])

            def local_visual(name):
                assert name == "ViT-B/16"
                model, _ = clip.load(str(HOME / "cache/models/ViT-B-16.pt"), device="cpu", jit=False)
                model.visual.register_forward_pre_hook(
                    lambda module, inputs: (inputs[0].to(module.conv1.weight.dtype),))
                return model.visual

            backbones.clip_imageencoder = local_visual
        assert hp.batch_size == BATCH and hp.optimizer == "adam" and hp.weight_decay == 0
        assert not hp.swad and not hp.val_augment
        assert hp.model == ("resnet50" if method == "ERM" else "clip_vit-b16_lora")
        assert hp.lr == (0.00005 if method == "ERM" else 0.0005)
        klass = get_algorithm_class(method)
        assert not klass.transforms
        model = klass((3, 224, 224), 345, len(SOURCES), hp).cuda()
        if method == "PEGO":
            assert all("attn.qkv.linear_" in n or n.startswith("classifier.")
                       for n, p in model.named_parameters() if p.requires_grad)
        return model, hp
    finally:
        sys.path[:2] = []
        for name in list(sys.modules):
            if name == "domainbed" or name.startswith("domainbed."):
                del sys.modules[name]
        sys.modules.update(native)


def evaluate(model, hp, in_splits, out_splits, step, smoke):
    meta = []
    for part, splits, offset in (("in", in_splits, 0), ("out", out_splits, 6)):
        for env in ACTIVE:
            split, weights = splits[env]
            assert weights is None
            if smoke:
                split = torch.utils.data.Subset(split, range(16))
            meta.append((f"env{env}_{part}", {
                "dataset": split, "batch_size": hp.test_batchsize, "num_workers": WORKERS,
                "generator": loader_generator(SEED, "eval", offset + env),
            }, weights))
    evaluator = Evaluator([REAL], meta, 6, logging.getLogger(__name__), evalmode="all")
    evaluator.train_envs = list(SOURCES)
    with preserve_training_rng():
        acc, scores = evaluator.evaluate(model)
    assert len(acc) == 8 and math.isclose(scores["train_out"], sum(acc[f"env{i}_out"] for i in SOURCES)/3)
    assert scores["test_in"] == acc["env4_in"] and scores["test_out"] == acc["env4_out"]
    detailed = {f"{DOMAINS[i].capitalize()}_{part}_acc": acc[f"env{i}_{part}"]
                for i in ACTIVE for part in ("in", "out")}
    step_record = {"step": step, "updates": step+1, "iid": scores["test_in"], **scores, **detailed}
    return step_record


def train(method, smoke):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_args = SimpleNamespace(fixed_fold_seed=True, hparams_seed=0, seed=SEED)
    reset_training_rng(seed_args, [REAL])
    _, in_splits, out_splits = split_data()
    protocol = json.loads((RUN / "protocol.json").read_text())
    assert digest(RUN / "splits.npz") == protocol["sha256"]
    with np.load(RUN / "splits.npz", allow_pickle=False) as saved:
        for name, values in split_arrays(in_splits, out_splits).items():
            np.testing.assert_array_equal(values, saved[name])
    model, hp = make_model(method)
    dest = RUN / method / ("smoke" if smoke else "formal")
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "model.json", {
        "method": method, "backbone": "ImageNet-1K V1 ResNet-50" if method == "ERM" else "OpenAI CLIP ViT-B/16",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "hparams": dict(hp), "protocol": protocol["sha256"], "seed": SEED,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "gpu": torch.cuda.get_device_name(), "code": git_head(CODE),
    })
    iterator = training_batches(in_splits)
    reference = json.loads((RUN / "sampling_reference.json").read_text())["updates"]
    observed = []
    records = []
    best = None
    total = DIAGNOSTIC_UPDATES if smoke else STEPS
    torch.cuda.reset_peak_memory_stats()
    model.train()
    with (dest / "updates.jsonl").open("x", buffering=1) as log, (dest / "checkpoints.jsonl").open("x", buffering=1) as checks:
        for step in range(total):
            batches = next(iterator)
            if step < DIAGNOSTIC_UPDATES:
                traced = observed_indices(batches, in_splits)
                assert traced == reference[step], (method, step, traced)
                observed.append(traced)
                write_json(dest / "sampling.json", {"updates": observed})
            losses = model.update(x=[batch["x"].cuda() for batch in batches],
                                  y=[batch["y"].cuda() for batch in batches], step=step)
            assert all(math.isfinite(float(x)) for x in losses.values()), losses
            log.write(json.dumps({"step": step, "updates": step+1, **losses}, allow_nan=False) + "\n")
            if step % CHECK == 0 or step == total-1:
                print(f"{method}: evaluating step {step}, updates {step+1}", flush=True)
                record = evaluate(model, hp, in_splits, out_splits, step, smoke)
                checks.write(json.dumps(record, allow_nan=False) + "\n")
                records.append(record)
                selected = best_record(records)
                if selected is not best:
                    best = selected
                    if not smoke:
                        temp = dest / "best.tmp"
                        torch.save({"step": step, "state_dict": model.state_dict()}, temp)
                        temp.replace(dest / "best.pt")
                    write_json(dest / "selected.json", best)
                print(json.dumps(record, allow_nan=False), flush=True)
    write_json(dest / "complete.json", {"updates": total, "best": best, "sha256": protocol["sha256"],
                                       "peak_vram_mib": math.ceil(torch.cuda.max_memory_reserved()/2**20)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "ERM", "PEGO"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        train(args.action, args.smoke)
