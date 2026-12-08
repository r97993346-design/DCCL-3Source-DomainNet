import collections
import itertools
import json
import time
import copy
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.utils.data
from domainbed.mmd import mmd_loss
from domainbed.datasets import get_dataset, split_dataset
from domainbed.datasets.transforms import clip_basic
from domainbed import algorithms
from domainbed.evaluator import Evaluator
from domainbed.lib import misc
from domainbed.lib import swa_utils
from domainbed.lib.query import Q
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader
from domainbed.lib.cipt_lr_schedule import make_cipt_lr_scheduler
from domainbed import swad as swad_module


if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def json_handler(v):
    if isinstance(v, (Path, range)):
        return str(v)
    raise TypeError(f"`{type(v)}` is not JSON Serializable")


def resolve_loader_workers(args, dataset):
    """Keep legacy defaults while allowing separate training/evaluation limits."""
    train_workers = getattr(args, "num_workers", None)
    if train_workers is None:
        train_workers = dataset.N_WORKERS
    eval_workers = getattr(args, "eval_num_workers", None)
    if eval_workers is None:
        eval_workers = train_workers
    if train_workers < 0 or eval_workers < 0:
        raise ValueError("DataLoader worker counts must be non-negative")
    return train_workers, eval_workers


def reset_training_rng(args, test_envs):
    """Reset the training RNG for one independent target fold."""
    args.hparams_seed = getattr(args, "hparams_seed", 0)
    if not getattr(args, "fixed_fold_seed", False):
        args.seed = misc.seed_hash(
            args.dataset, args.algorithm, list(test_envs), args.hparams_seed, args.trial_seed
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # Seeds both CPU and CUDA generators.


def loader_generator(seed, split, env):
    """Use the same per-split loader seed formula as the DPLCLIP baseline."""
    return torch.Generator().manual_seed(misc.seed_hash(seed, "DPLCLIP", split, env))


@contextmanager
def preserve_training_rng():
    """Keep evaluation in the main process from advancing the training RNG."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def train(test_envs, args, hparams, n_steps, checkpoint_freq, logger, writer, target_env=None):
    logger.info("")
    is_cipt = args.algorithm == "CIPTDCCL"
    cache_eval_visual = getattr(args, "cipt_cache_eval_visual", False)
    if cache_eval_visual and (
        not is_cipt
        or hparams.get("cipt_objective") != "env_anchor"
        or hparams.get("cipt_env_inference", "e_only") != "e_only"
        or hparams.get("val_augment")
        or hparams.get("swad")
        or hparams.get("indomain_test")
        or args.debug
        or not getattr(args, "source_only_selection", False)
    ):
        raise ValueError(
            "Evaluation visual caching requires CIPTDCCL env_anchor E-only, "
            "deterministic evaluation, source-only selection, and SWAD/debug off"
        )
    source_sampling = getattr(args, "source_sampling", "domain_balanced")
    epochs = getattr(args, "epochs", None)
    warmup_epochs = getattr(args, "cipt_contrastive_warmup_epochs", None)
    if epochs is not None and (epochs < 1 or source_sampling != "pooled_shuffle"):
        raise ValueError("Epoch training requires a positive epoch count and pooled_shuffle")
    if warmup_epochs is not None and (epochs is None or warmup_epochs < 0):
        raise ValueError("Contrastive warmup epochs require epoch training and a non-negative count")
    if source_sampling == "pooled_shuffle":
        if (
            args.algorithm != "CIPTDCCL"
            or hparams.get("cipt_objective") != "env_anchor"
        ):
            raise ValueError("pooled_shuffle requires CIPTDCCL env_anchor")
        if hparams["class_balanced"]:
            raise ValueError("pooled_shuffle requires class_balanced=false")

    # Hash the original domain IDs before any DomainNet remapping.
    args.real_test_envs = list(test_envs)
    reset_training_rng(args, args.real_test_envs)
    logger.info(
        "Fold RNG: strategy=%s, test_envs=%s, seed=%d, hparams_seed=%d, trial_seed=%d",
        "fixed" if getattr(args, "fixed_fold_seed", False) else "domainbed_sweep",
        args.real_test_envs, args.seed, args.hparams_seed, args.trial_seed,
    )

    #######################################################
    # setup dataset & loader
    #######################################################
    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    dataset, in_splits, out_splits = get_dataset(test_envs, args, hparams, algorithm_class)

    if args.dataset == "DomainNet" and args.source_envs is not None and args.target_env is not None:
        # For filtered DomainNet, target domain is appended after sources.
        # Remap both test_envs and optional target_env from original DomainNet ids
        # to the filtered dataset index space before any environment-name lookup.
        remapped_target_env = len(args.source_envs)
        test_envs = [remapped_target_env]
        if target_env is not None:
            target_env = remapped_target_env

    test_splits = []

    if hparams.indomain_test > 0.0:
        logger.info("!!! In-domain test mode On !!!")
        assert hparams["val_augment"] is False, (
            "indomain_test split the val set into val/test sets. "
            "Therefore, the val set should be not augmented."
        )
        val_splits = []
        for env_i, (out_split, _weights) in enumerate(out_splits):
            n = len(out_split) // 2
            seed = misc.seed_hash(args.trial_seed, env_i)
            val_split, test_split = split_dataset(out_split, n, seed=seed)
            val_splits.append((val_split, None))
            test_splits.append((test_split, None))
            logger.info(
                "env %d: out (#%d) -> val (#%d) / test (#%d)"
                % (env_i, len(out_split), len(val_split), len(test_split))
            )
        out_splits = val_splits

    if target_env is not None:
        testenv_name = f"te_{dataset.environments[target_env]}"
        logger.info(f"Target env = {target_env}")
    else:
        testenv_properties = [str(dataset.environments[i]) for i in test_envs]
        testenv_name = "te_" + "_".join(testenv_properties)

    logger.info(
        "Testenv name escaping {} -> {}".format(testenv_name, testenv_name.replace(".", ""))
    )
    testenv_name = testenv_name.replace(".", "")
    logger.info(f"Test envs = {test_envs}, name = {testenv_name}")

    n_envs = len(dataset)
    train_envs = sorted(set(range(n_envs)) - set(test_envs))
    iterator = misc.SplitIterator(test_envs)
    batch_sizes = np.full([n_envs], hparams["batch_size"], dtype=int)
    batch_sizes[test_envs] = 0
    batch_sizes = batch_sizes.tolist()

    train_workers, eval_workers = resolve_loader_workers(args, dataset)
    logger.info("Source sampling: %s", source_sampling)
    if source_sampling == "pooled_shuffle":
        pooled_dataset = torch.utils.data.ConcatDataset([in_splits[i][0] for i in train_envs])
        pooled_loader = FastDataLoader(
            dataset=pooled_dataset,
            batch_size=sum(batch_sizes),
            num_workers=train_workers,
            shuffle=True,
            generator=loader_generator(args.seed, "train", "pooled"),
        )
        steps_per_epoch = len(pooled_loader)
        logger.info(
            "Pooled source training: samples=%d, batch_size=%d, steps_per_epoch=%d, "
            "train_workers=%d, eval_workers=%d per loader",
            len(pooled_dataset), sum(batch_sizes), steps_per_epoch, train_workers, eval_workers,
        )
        # Reuse the shuffled loader for each pass while keeping the step-based loop.
        train_loaders = [itertools.chain.from_iterable(itertools.repeat(pooled_loader))]
    else:
        logger.info(f"Batch sizes for each domain: {batch_sizes} (total={sum(batch_sizes)})")
        steps_per_epochs = [
            len(env) / batch_size
            for (env, _), batch_size in iterator.train(zip(in_splits, batch_sizes))
        ]
        steps_per_epoch = min(steps_per_epochs)
        prt_steps = ", ".join([f"{step:.2f}" for step in steps_per_epochs])
        logger.info(f"steps-per-epoch for each domain: {prt_steps} -> min = {steps_per_epoch:.2f}")
        logger.info(
            f"DataLoader workers: train={train_workers} per source domain "
            f"({train_workers * len(train_envs)} total), eval={eval_workers} per loader"
        )
        train_loaders = [
            InfiniteDataLoader(
                dataset=env,
                weights=env_weights,
                batch_size=batch_size,
                num_workers=train_workers,
                generator=loader_generator(args.seed, "train", env.env_id) if is_cipt else None,
            )
            for (env, env_weights), batch_size in iterator.train(zip(in_splits, batch_sizes))
        ]

    if epochs is not None:
        n_steps = epochs * steps_per_epoch
        checkpoint_freq = steps_per_epoch
        logger.info(
            "Epoch budget: %d epochs x %d updates = %d updates; evaluate at each epoch end",
            epochs, steps_per_epoch, n_steps,
        )
        if warmup_epochs is not None:
            hparams = copy.deepcopy(hparams)
            warmup_steps = warmup_epochs * steps_per_epoch
            hparams["cipt_contrastive_warmup_steps"] = warmup_steps
            logger.info("Contrastive warmup: %d epochs = %d updates", warmup_epochs, warmup_steps)

    # setup eval loaders
    eval_loaders_kwargs = []
    for i, (env, _) in enumerate(in_splits + out_splits + test_splits):
        if cache_eval_visual and (
            env.transforms != {"x": clip_basic}
            or not (env.cipt_pure or env.cipt_single_view)
        ):
            raise ValueError("Evaluation visual caching requires the single-view fixed CLIP transform")
        batchsize = hparams["test_batchsize"]
        loader_kwargs = {
            "dataset": env,
            "batch_size": batchsize,
            "num_workers": eval_workers,
        }
        if is_cipt:
            loader_kwargs["generator"] = loader_generator(args.seed, "eval", i)
        if args.prebuild_loader:
            loader_kwargs = FastDataLoader(**loader_kwargs)
        eval_loaders_kwargs.append(loader_kwargs)

    eval_weights = [None for _, weights in (in_splits + out_splits + test_splits)]
    eval_loader_names = ["env{}_in".format(i) for i in range(len(in_splits))]
    eval_loader_names += ["env{}_out".format(i) for i in range(len(out_splits))]
    eval_loader_names += ["env{}_inTE".format(i) for i in range(len(test_splits))]
    eval_meta = list(zip(eval_loader_names, eval_loaders_kwargs, eval_weights))

    #######################################################
    # setup algorithm (model)
    #######################################################
    hparams["total_num_domains"] = len(dataset)
    if args.algorithm == "CIPTDCCL":
        if hasattr(dataset, "datasets") and dataset.datasets:
            hparams["cipt_class_names"] = list(dataset.datasets[0].classes)
        else:
            hparams["cipt_class_names"] = [
                "class {}".format(i) for i in range(dataset.num_classes)
            ]

    algorithm = algorithm_class(
        dataset.input_shape,
        dataset.num_classes,
        len(dataset) - len(test_envs),
        hparams,
    )
    num_class = dataset.num_classes
    algorithm.to(device)

    n_params = sum([p.numel() for p in algorithm.parameters()])
    logger.info("# of params = %d" % n_params)

    lr_scheduler = None
    if args.algorithm == "CIPTDCCL":
        schedule_periods = epochs if epochs is not None else n_steps
        lr_scheduler = make_cipt_lr_scheduler(algorithm, hparams, schedule_periods)
        if lr_scheduler is not None:
            logger.info(
                "CIPT cosine LR: initial=%s, eta_min=%s, T_max=%d %s",
                [g["lr"] for g in algorithm.optimizer.param_groups],
                hparams.get("cipt_lr_min", 0.0),
                schedule_periods,
                "epochs" if epochs is not None else "steps",
            )

    train_minibatches_iterator = zip(*train_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])
    ind_grad_by_step = {}

    #######################################################
    # start training loop
    #######################################################
    evaluator = Evaluator(
        test_envs,
        eval_meta,
        n_envs,
        logger,
        evalmode=args.evalmode,
        debug=args.debug,
        target_env=target_env,
        cache_visual=cache_eval_visual,
    )

    swad = None
    if hparams["swad"]:
        swad_algorithm = swa_utils.AveragedModel(algorithm)
        swad_cls = getattr(swad_module, hparams["swad"])
        swad = swad_cls(evaluator, **hparams.swad_kwargs)

    last_results_keys = None
    records = []
    epochs_path = args.out_dir / "results.jsonl"
    algorithm.re_w = False
    swad_dead_logged = False

    for step in range(n_steps):
        step_start_time = time.time()
        epoch_end = epochs is not None and (step + 1) % checkpoint_freq == 0

        batches_dictlist = next(train_minibatches_iterator)
        batches = misc.merge_dictlist(batches_dictlist)
        batches = {
            key: [tensor.to(device) for tensor in tensorlist]
            for key, tensorlist in batches.items()
        }

        inputs = {**batches, "step": step}
        # Log the LR *used* for this optimizer update, rather than the LR set
        # for the next step. In CIPTDCCL, optimizer.step() runs in update().
        used_lr = (
            float(algorithm.optimizer.param_groups[0]["lr"])
            if lr_scheduler is not None else None
        )
        used_group_lrs = {g.get("group_name", "all"): float(g["lr"]) for g in algorithm.optimizer.param_groups} if is_cipt else {}
        step_vals = algorithm.update(**inputs)
        if lr_scheduler is not None:
            step_vals["lr"] = used_lr
            if epochs is None or epoch_end:
                lr_scheduler.step()

        for key, val in step_vals.items():
            checkpoint_vals[key].append(val)
        if "ind_grad_e_cls_norm" in step_vals:
            ind_grad_by_step[step] = {
                key: value for key, value in step_vals.items() if key.startswith("ind_grad_")
            }
        checkpoint_vals["step_time"].append(time.time() - step_start_time)

        if args.log:
            with open("loss_analysis.txt", "a+") as f:
                f.write(
                    "step {}:".format(step)
                    + str(step_vals["ce_loss"])
                    + " "
                    + str(step_vals["sup_cl_loss"])
                    + " "
                    + str(step_vals["pre_cl_loss"])
                    + "\n"
                )

        if swad and not getattr(swad, "dead_valley", False):
            # `swad_algorithm` is the segment model used by standard SWAD.
            # Once LossValley is dead, SWAD stops collecting parameters while
            # the base model continues to the fixed training budget.
            swad_algorithm.update_parameters(algorithm, step=step)

        if (epoch_end or (epochs is None and step % checkpoint_freq == 0)
                or (is_cipt and step == n_steps - 1)):
            results = {
                "step": step,
                "epoch": (step + 1) // steps_per_epoch if epochs is not None else step / steps_per_epoch,
            }

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)
            if is_cipt and hparams.get("cipt_contrastive_type") == "clip_guided_supcon" and lr_scheduler is not None:
                results.update(actual_lr=used_lr, optimizer_updates=step + 1,
                               scheduler_updates=lr_scheduler.last_epoch)

            eval_start_time = time.time()
            with preserve_training_rng() if is_cipt else nullcontext():
                accuracies, summaries = evaluator.evaluate(algorithm)
            results["eval_time"] = time.time() - eval_start_time
            if cache_eval_visual:
                results["eval_visual_cache_hit_splits"] = evaluator.visual_cache.hit_splits
                results["eval_visual_cache_bytes"] = evaluator.visual_cache.size_bytes

            results_keys = (
                list(summaries.keys()) + sorted(accuracies.keys()) + list(results.keys())
            )
            if is_cipt:
                results.update({"actual_lr_" + name: value for name, value in used_group_lrs.items()})
            results.update(summaries)
            results.update(accuracies)

            if results_keys != last_results_keys:
                logger.info(misc.to_row(results_keys))
                last_results_keys = results_keys
            logger.info(misc.to_row([results[key] for key in results_keys]))
            records.append(copy.deepcopy(results))

            results.update({"hparams": dict(hparams), "args": vars(args)})
            if hasattr(algorithm, "ind_mode"):
                results["ind_mode"] = algorithm.ind_mode
            if "condcov_valid_classes" in checkpoint_vals:
                results["condcov_valid_classes_per_batch"] = [
                    int(count) for count in checkpoint_vals["condcov_valid_classes"]
                ]
            if ind_grad_by_step:
                results["ind_grad_by_step"] = ind_grad_by_step
                ind_grad_by_step = {}
            with open(epochs_path, "a") as f:
                f.write(json.dumps(results, sort_keys=True, default=json_handler) + "\n")

            checkpoint_vals = collections.defaultdict(lambda: [])

            writer.add_scalars_with_prefix(summaries, step, f"{testenv_name}/summary/")
            writer.add_scalars_with_prefix(accuracies, step, f"{testenv_name}/all/")

            if args.model_save and step >= args.model_save:
                ckpt_dir = args.out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)

                test_env_str = ",".join(map(str, test_envs))
                filename = "TE{}_{}.pth".format(test_env_str, step)
                if len(test_envs) > 1 and target_env is not None:
                    train_env_str = ",".join(map(str, train_envs))
                    filename = f"TE{target_env}_TR{train_env_str}_{step}.pth"
                path = ckpt_dir / filename

                save_dict = {
                    "args": vars(args),
                    "model_hparams": dict(hparams),
                    "test_envs": test_envs,
                    "model_dict": algorithm.cpu().state_dict(),
                }
                algorithm.cuda()
                if not args.debug:
                    torch.save(save_dict, path)
                else:
                    logger.debug("DEBUG Mode -> no save (org path: %s)" % path)

            if swad and not getattr(swad, "dead_valley", False):
                def prt_results_fn(results, avgmodel):
                    step_str = f" [{avgmodel.start_step}-{avgmodel.end_step}]"
                    row = misc.to_row(
                        [results[key] for key in results_keys if key in results]
                    )
                    logger.info(row + step_str)

                swad.update_and_evaluate(
                    swad_algorithm,
                    results["train_out"],
                    results["tr_outloss"],
                    prt_results_fn,
                )

                if getattr(swad, "dead_valley", False) and not swad_dead_logged:
                    logger.info(
                        "SWAD valley is dead -> freeze SWAD averaging; "
                        "main training continues to the fixed step budget."
                    )
                    swad_dead_logged = True

                if not getattr(swad, "dead_valley", False):
                    swad_algorithm = swa_utils.AveragedModel(algorithm)  # reset

        if step % args.tb_freq == 0:
            writer.add_scalars_with_prefix(
                step_vals, step, f"{testenv_name}/summary/"
            )

    # final prediction
    logger.info("---")
    records = Q(records)
    iid_best = records.argmax("train_out")["test_in"]
    last = records[-1]["test_in"]

    if hparams.indomain_test:
        in_key = "train_inTE"
    else:
        in_key = "train_out"

    iid_best_indomain = records.argmax("train_out")[in_key]
    last_indomain = records[-1][in_key]

    ret = {
        "iid": iid_best,
        "last": last,
        "last (inD)": last_indomain,
        "iid (inD)": iid_best_indomain,
    }

    if not getattr(args, "source_only_selection", False):
        ret = {"oracle": records.argmax("test_out")["test_in"], **ret}

    # Evaluate SWAD.
    #
    # The final SWAD-only evaluation happens after the base training trajectory
    # for this target domain is already complete.  Evaluation/data-loader code
    # may still advance the process-wide Python/NumPy/PyTorch RNG states.  Since
    # train_all.py runs target domains sequentially in the same process, that
    # would make the *next* target domain start from a different RNG state when
    # SWAD is enabled and can change its ordinary IID result.
    #
    # Snapshot and restore RNG states around this final SWAD-only stage so SWAD
    # remains an additional model-selection/evaluation path and cannot perturb
    # the following target-domain run.  We intentionally do NOT restore model,
    # optimizer, AveragedModel, or LossValley state.
    if swad:
        py_rng_state = random.getstate()
        np_rng_state = np.random.get_state()
        torch_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )

        try:
            swad_algorithm = swad.get_final_model()

            if hparams["freeze_bn"] is False:
                bn_steps = 500 if not args.debug else 10
                logger.warning(f"Update SWAD BN statistics for {bn_steps} steps ...")
                swa_utils.update_bn(
                    train_minibatches_iterator, swad_algorithm, bn_steps
                )

            logger.warning("Evaluate SWAD ...")
            accuracies, summaries = evaluator.evaluate(swad_algorithm)
            results = {**summaries, **accuracies}
            start = swad_algorithm.start_step
            end = swad_algorithm.end_step
            step_str = f" [{start}-{end}]  (N={swad_algorithm.n_averaged})"
            row = (
                misc.to_row([results[key] for key in results_keys if key in results])
                + step_str
            )
            logger.info(row)

            ret["SWAD"] = results["test_in"]
            ret["SWAD (inD)"] = results[in_key]
        finally:
            random.setstate(py_rng_state)
            np.random.set_state(np_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

    for k, acc in ret.items():
        logger.info(f"{k} = {acc:.3%}")

    return ret, records

