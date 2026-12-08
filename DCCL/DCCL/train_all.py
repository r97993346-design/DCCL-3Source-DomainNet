import argparse
import collections
import copy
import itertools
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from sconf import Config
from prettytable import PrettyTable

from domainbed.datasets import get_dataset
from domainbed.datasets import datasets as datasets_registry
from domainbed import hparams_registry
from domainbed.algorithms.cipt_ind import IND_MODES, resolve_ind_config
from domainbed.lib import misc
from domainbed.lib.writers import get_writer
from domainbed.lib.logger import Logger
from domainbed.trainer import train
from domainbed.lib.cl_hparams import setup_alg_hparams


def apply_weak_erm_hparams(hparams):
    """Apply intentionally weak-but-pretrained ERM baseline settings.

    Weak ERM keeps the same ImageNet-pretrained backbone initialization as
    DCCL for a fair backbone comparison, but disables SWAD model averaging.
    This makes the baseline weaker without removing the shared pretraining.
    """
    hparams["pretrained"] = True
    hparams["swad"] = None
    return hparams


def apply_explicit_hparam_cli(parser, args, hparams, argv):
    """Keep explicit argparse hparams above YAML presets, as documented.

    Unknown --key value options are already applied by Config.argv_update.
    Only explicitly supplied known options are reapplied; parser defaults must
    not overwrite settings such as an adaptive selector in an experiment YAML.
    """
    supplied = {token.split("=", 1)[0] for token in argv}
    for action in parser._actions:
        if action.dest in hparams and supplied.intersection(action.option_strings):
            hparams[action.dest] = getattr(args, action.dest)
    return hparams


def default_cipt_eval_visual_cache(args, hparams):
    """Enable fold-local caching for the deterministic CLIP SupCon evaluation path."""
    return (
        args.dataset in {"VLCS", "PACS", "OfficeHome"}
        and args.algorithm == "CIPTDCCL"
        and args.source_only_selection
        and hparams.get("cipt_objective") == "env_anchor"
        and hparams.get("ind_mode") == "condcov"
        and hparams.get("cipt_env_constraint") == "relative_distance"
        and hparams.get("cipt_contrastive_type") == "clip_guided_supcon"
        and hparams.get("cipt_env_inference", "e_only") == "e_only"
        and hparams.get("cipt_enabled")
        and not hparams.get("cipt_use_aug_view")
        and not hparams.get("val_augment")
        and not hparams.get("indomain_test")
        and not hparams.get("swad")
        and not args.debug
    )


def main():
    parser = argparse.ArgumentParser(description="Domain generalization")
    parser.add_argument("name", type=str)
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--data_dir", type=str, default="datadir/")
    parser.add_argument("--dataset", type=str, default="PACS")
    parser.add_argument("--algorithm", type=str, default="DCCL")
    parser.add_argument(
        "--trial_seed",
        type=int,
        default=0,
        help="Trial number (used for seeding split_dataset and random_hparams).",
    )
    parser.add_argument("--prompt_lr", type=float, default=None, help="Prompt LR; omitted keeps original LR.")
    parser.add_argument("--freeze_prompt", action=argparse.BooleanOptionalAction, default=False, help="Keep initialized Prompt in forward but stop its updates.")
    parser.add_argument("--hparams_seed", type=int, default=0,
                        help="DomainBed sweep hash input; keeps the configured hparams.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Training seed when --fixed_fold_seed is enabled.")
    parser.add_argument("--fixed_fold_seed", action="store_true",
                        help="Reset each target fold to the explicit --seed value.")
    parser.add_argument("--source_only_selection", action="store_true",
                        help="Report source-selected checkpoints without the Oracle metric.")
    training_budget = parser.add_mutually_exclusive_group()
    training_budget.add_argument(
        "--steps", type=int, default=None, help="Number of steps. Default is dataset-dependent."
    )
    training_budget.add_argument(
        "--epochs", type=int, help="Train for this many complete pooled source passes."
    )
    parser.add_argument(
        "--checkpoint_freq",
        type=int,
        default=None,
        help="Checkpoint every N steps. Default is dataset-dependent.",
    )
    parser.add_argument("--test_envs", type=int, nargs="+", default=None)  # sketch in PACS
    parser.add_argument("--source_envs", type=int, nargs="+", default=None, help="Source env indices for DomainNet (e.g., 0 1 2)")
    parser.add_argument("--target_env", type=int, default=None, help="Target env index for DomainNet (e.g., 5)")
    parser.add_argument("--erm_baseline", choices=["weak", "matched"], default="weak", help="ERM baseline mode for DomainNet auto sweep: weak keeps ImageNet pretraining but disables SWAD; matched uses the same backbone/SWAD settings as the main run.")
    parser.add_argument("--domainnet_auto_source_count", type=int, default=3, choices=[3, 5], help="Number of source domains to use when automatically sweeping DomainNet combinations without --source_envs/--target_env. Use 3 for the original 3-source sweep or 5 for the full 5-source sweep.")
    parser.add_argument("--weak_erm", action="store_true", help="When --algorithm ERM is run directly, use the weak ERM baseline settings (ImageNet pretrained backbone, no SWAD).")
    parser.add_argument("--holdout_fraction", type=float, default=0.2)
    parser.add_argument(
        "--source_sampling",
        choices=("domain_balanced", "pooled_shuffle"),
        help="Use separate source loaders, or shuffle all source training splits together.",
    )
    parser.add_argument("--model_save", default=None, type=int, help="Model save start step")
    parser.add_argument(
        "--num_workers", type=int, default=None,
        help="DataLoader workers per source domain; default uses the dataset setting.",
    )
    parser.add_argument(
        "--eval_num_workers", type=int, default=None,
        help="Workers per evaluation loader; default follows --num_workers; 0 loads in the main process.",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--tb_freq", default=10)
    parser.add_argument("--debug", action="store_true", help="Run w/ debug mode")
    parser.add_argument("--show", action="store_true", help="Show args and hparams w/o run")
    parser.add_argument(
        "--evalmode",
        choices=("fast", "all"),
        help="[fast, all]. if fast, ignore train_in datasets in evaluation time.",
    )
    parser.add_argument("--prebuild_loader", action="store_true", help="Pre-build eval loaders")
    parser.add_argument("--cipt_cache_eval_visual", action=argparse.BooleanOptionalAction,
                        default=None, help="Cache frozen CLIP visual features for evaluation only "
                        "(default: enabled for eligible PACS, VLCS, and OfficeHome CondCov + RD + CLIP SupCon runs)")
    parser.add_argument("--model", type=str, default="resnet50", help="Backbone model architecture")
    parser.add_argument("--label_ratio", type=float, default=1.0, help="Ratio of labeled data to use")
    
    # Core DCCL hyperparameters (main tuning parameters)
    parser.add_argument("--l", type=float, default=1, help="Weight for contrastive loss between augmented views")
    parser.add_argument(
        "--l_d",
        type=float,
        default=None,
        help="Override weight for domain/generative regularization loss"
    )

    parser.add_argument(
        "--l_layer",
        type=float,
        default=None,
        help="Override weight for pretrained anchoring loss"
    )
    parser.add_argument("--t", type=float, default=0.1, help="Temperature parameter for contrastive loss")
    parser.add_argument("--t_pre", type=float, default=0.2, help="Temperature parameter for pre-trained feature contrastive loss")
    parser.add_argument("--n_layer", type=int, default=1, help="Number of layers in projection head")
    
    # Additional DCCL options (not in use, only for debugging and testing ideas)
    parser.add_argument("--sample_d", action="store_true", help="Enable domain-aware positive sampling")
    parser.add_argument("--re_w", action="store_true", help="Re-weight negative samples based on domain information")
    parser.add_argument("--sup", action="store_false", help="Use supervised contrastive learning (default: True)")
    parser.add_argument("--mix", type=float, default=0, help="Weight for sample mixing in dataset preprocessing")
    parser.add_argument("--aug", type=float, default=0, help="Probability of applying CutMix data augmentation")
    parser.add_argument("--two_ce", action="store_true", help="Use dual cross-entropy loss on both original and augmented views")
    parser.add_argument("--pos_mask", action="store_true", help="Apply positive mask in contrastive loss")
    parser.add_argument("--TN", action="store_true", help="Enable Transform Network for adversarial data augmentation")
    parser.add_argument("--lamda", type=float, default=5, help="Weight coefficient for Transform Network sparsity loss")
    parser.add_argument("--start_epoch", type=int, default=1000, help="Starting epoch for certain operations")
    parser.add_argument("--log", action="store_true", help="Enable detailed logging")
    parser.add_argument("--cipt_enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cipt_clip_backbone", default="ViT-B/16")
    parser.add_argument("--cipt_clip_path", default="", help="Local OpenAI CLIP checkpoint (offline-safe)")
    parser.add_argument("--cipt_beta", type=float, default=4.0)
    parser.add_argument("--cipt_gamma", type=float, default=5.0)
    parser.add_argument("--ind_mode", choices=IND_MODES,
                        help="E/S IND objective; omitted uses the legacy CIPT switch.")
    parser.add_argument("--cipt_condcov_weight", type=float)
    parser.add_argument("--cipt_coopood_weight", type=float)
    parser.add_argument("--ind_grad_steps", type=int, nargs="+",
                        help="Zero-based updates for feature-gradient diagnostics in each target fold.")
    parser.add_argument("--cipt_k", type=int, default=4)
    parser.add_argument("--cipt_prompt_length", type=int, default=16)
    parser.add_argument("--cipt_prompt_init", default="a photo of a")
    parser.add_argument("--cipt_tda_heads", type=int, default=1)
    parser.add_argument(
        "--cipt_selector_mode", choices=["random", "all", "adaptive"],
        default="random",
        help="B5a/B5c selection: original random K, full bank, or per-image Safe-Diverse K",
    )
    parser.add_argument("--cipt_selector_candidates", type=int, default=8)
    parser.add_argument("--cipt_contrastive_weight", type=float, default=1.0)
    parser.add_argument(
        "--cipt_contrastive_warmup_epochs",
        type=int,
        help="Ramp contrastive weight over this many complete source passes (requires --epochs).",
    )
    parser.add_argument("--cipt_debug_shapes", action="store_true")
    parser.add_argument(
        "--output_root",
        type=str,
        default="train_output",
        help="Root directory for training outputs"
    )
    args, left_argv = parser.parse_known_args()
    is_cipt = args.algorithm == "CIPTDCCL"
    if args.evalmode is None:
        args.evalmode = "all" if is_cipt else "fast"
    if is_cipt:
        args.source_only_selection = True
        if args.epochs is None:
            if args.steps is None:
                args.steps = 5001
            if args.checkpoint_freq is None:
                args.checkpoint_freq = 300
            if args.steps < 1 or args.checkpoint_freq < 1:
                parser.error("CIPT requires positive steps and checkpoint_freq")
    if args.cipt_contrastive_warmup_epochs is not None:
        if args.epochs is None or args.cipt_contrastive_warmup_epochs < 0:
            parser.error("--cipt_contrastive_warmup_epochs requires --epochs and a non-negative count")
        if any(token.split("=", 1)[0] == "--cipt_contrastive_warmup_steps" for token in left_argv):
            parser.error("Specify contrastive warmup in either epochs or steps")
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if args.checkpoint_freq is not None or args.debug:
            parser.error("--epochs evaluates every epoch and cannot be combined with --checkpoint_freq or --debug")
        if args.source_sampling == "domain_balanced":
            parser.error("--epochs requires pooled_shuffle source sampling")
    if args.source_sampling is None:
        args.source_sampling = "pooled_shuffle" if args.epochs is not None else "domain_balanced"
    for worker_option in ("num_workers", "eval_num_workers"):
        worker_value = getattr(args, worker_option)
        if worker_value is not None and worker_value < 0:
            parser.error("--{} must be non-negative".format(worker_option))

    # setup hparams
    hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    hparams = setup_alg_hparams(hparams, args)
    keys = ["config.yaml"] + args.configs
    keys = [open(key, encoding="utf8") for key in keys]
    if is_cipt:
        # Apply CIPT defaults before experiment configs and CLI overrides.
        keys.insert(1, StringIO("test_batchsize: 64\n"))
    hparams = Config(*keys, default=hparams)
    hparams.argv_update(left_argv)
    apply_explicit_hparam_cli(parser, args, hparams, sys.argv[1:])
    if args.algorithm == "CIPTDCCL":
        try:
            resolve_ind_config(hparams)
        except ValueError as error:
            parser.error(str(error))
    if args.algorithm == "ERM" and args.weak_erm:
        hparams = apply_weak_erm_hparams(hparams)
    if args.cipt_cache_eval_visual is None:
        args.cipt_cache_eval_visual = bool(default_cipt_eval_visual_cache(args, hparams))

    # setup debug
    if args.debug:
        args.checkpoint_freq = 5
        args.steps = 10
        args.name += "_debug"

    timestamp = misc.timestamp()
    args.unique_name = f"{timestamp}_{args.name}"

    # path setup
    args.work_dir = Path(".")
    args.data_dir = Path(args.data_dir)

    args.out_root = Path(args.output_root) / args.dataset
    args.out_dir = args.out_root / args.unique_name
    args.out_dir.mkdir(exist_ok=True, parents=True)

    writer = get_writer(args.out_root / "runs" / args.unique_name)
    logger = Logger.get(args.out_dir / "log.txt")
    if args.debug:
        logger.setLevel("DEBUG")
    cmd = " ".join(sys.argv)
    logger.info(f"Command :: {cmd}")

    logger.nofmt("Environment:")
    logger.nofmt("\tPython: {}".format(sys.version.split(" ")[0]))
    logger.nofmt("\tPyTorch: {}".format(torch.__version__))
    logger.nofmt("\tTorchvision: {}".format(torchvision.__version__))
    logger.nofmt("\tCUDA: {}".format(torch.version.cuda))
    logger.nofmt("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    logger.nofmt("\tNumPy: {}".format(np.__version__))
    logger.nofmt("\tPIL: {}".format(PIL.__version__))

    # Different to DomainBed, we support CUDA only.
    assert torch.cuda.is_available(), "CUDA is not available"

    logger.nofmt("Args:")
    for k, v in sorted(vars(args).items()):
        logger.nofmt("\t{}: {}".format(k, v))

    logger.nofmt("HParams:")
    for line in hparams.dumps().split("\n"):
        logger.nofmt("\t" + line)

    if args.show:
        exit()

    # The trainer initializes the DomainBed sweep seed before each fold.
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = not args.deterministic

    domainnet_custom_split = (
        args.dataset == "DomainNet"
        and (args.source_envs is not None or args.target_env is not None)
    )
    if domainnet_custom_split:
        if args.source_envs is None or args.target_env is None:
            raise ValueError("For DomainNet custom split, --source_envs and --target_env must be provided together.")
        all_env_names = list(datasets_registry.DomainNet.ENVIRONMENTS)
        max_env_id = len(all_env_names) - 1
        invalid_source = [i for i in args.source_envs if i < 0 or i > max_env_id]
        if args.target_env < 0 or args.target_env > max_env_id:
            raise ValueError(f"Invalid --target_env={args.target_env}. Valid range is [0, {max_env_id}].")
        if invalid_source:
            raise ValueError(f"Invalid --source_envs={invalid_source}. Valid range is [0, {max_env_id}].")

    # Dummy datasets for logging information.
    # Real dataset will be re-assigned in train function.
    # test_envs only decide transforms. For filtered DomainNet, pass the
    # original target env id so get_dataset can remap it after filtering.
    dummy_test_envs = [args.target_env] if domainnet_custom_split else [0]
    dataset, _in_splits, _out_splits = get_dataset(dummy_test_envs, args, hparams)

    # print dataset information
    logger.nofmt("Dataset:")
    logger.nofmt(f"\t[{args.dataset}] #envs={len(dataset)}, #classes={dataset.num_classes}")
    for i, env_property in enumerate(dataset.environments):
        logger.nofmt(f"\tenv{i}: {env_property} (#{len(dataset[i])})")
    logger.nofmt("")

    if domainnet_custom_split:
        source_names = [all_env_names[i] for i in args.source_envs]
        target_name = all_env_names[args.target_env]
        logger.info(f"DomainNet custom split enabled: source_envs={args.source_envs} ({source_names}), target_env={args.target_env} ({target_name})")

    n_steps = checkpoint_freq = None
    if args.epochs is None:
        checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ
        org_n_steps = args.steps or dataset.N_STEPS
        n_steps = org_n_steps if is_cipt else (org_n_steps // checkpoint_freq) * checkpoint_freq + 1
        logger.info(f"checkpoint_freq = {checkpoint_freq}")
        if is_cipt:
            logger.info("Training budget: %d updates, including evaluation at the final step", n_steps)
        else:
            logger.info(f"n_steps is updated to {org_n_steps} => {n_steps} for checkpointing")
    else:
        logger.info("Training budget: %d complete source epochs per target", args.epochs)

    if args.dataset == "DomainNet" and args.source_envs is not None and args.target_env is not None:
        args.test_envs = [[args.target_env]]
        logger.info(f"Target test envs = {args.test_envs} (DomainNet custom split)")
    else:
        if not args.test_envs:
            args.test_envs = [[te] for te in range(len(dataset))]
        else:
            args.test_envs = [[te] for te in args.test_envs]
        logger.info(f"Target test envs = {args.test_envs}")

    ###########################################################################
    # Run
    ###########################################################################
    all_records = []
    results = collections.defaultdict(list)

    combo_rows = []
    run_all_domainnet_auto_sweep = (
        args.dataset == "DomainNet" and args.source_envs is None and args.target_env is None
    )
    if run_all_domainnet_auto_sweep:
        env_ids = list(range(len(dataset)))
        env_names = list(dataset.environments)
        erm_label = "ERM-weak" if args.erm_baseline == "weak" else "ERM"
        source_count = args.domainnet_auto_source_count
        if source_count >= len(dataset):
            raise ValueError(
                f"--domainnet_auto_source_count must be smaller than the number of DomainNet "
                f"environments ({len(dataset)}), got {source_count}."
            )
        logger.info(f"Running all DomainNet {source_count}-source->1-target combinations with {erm_label} baseline.")
        for tgt in env_ids:
            source_candidates = [e for e in env_ids if e != tgt]
            for srcs in itertools.combinations(source_candidates, source_count):
                run_args = copy.deepcopy(args)
                run_args.source_envs = list(srcs)
                run_args.target_env = tgt
                run_args.test_envs = [[tgt]]
                logger.info(
                    f"[Main] Combo source_envs={list(srcs)} ({[env_names[i] for i in srcs]}) -> "
                    f"target_env={tgt} ({env_names[tgt]})"
                )
                res, records = train(
                    [tgt], args=run_args, hparams=hparams, n_steps=n_steps,
                    checkpoint_freq=checkpoint_freq, logger=logger, writer=writer
                )
                erm_args = copy.deepcopy(run_args)
                erm_args.algorithm = "ERM"
                erm_args.weak_erm = args.erm_baseline == "weak"
                # Keep all runtime/config keys (for example `indomain_test`) to avoid
                # missing-key errors inside trainer while swapping only the algorithm.
                erm_hparams = copy.deepcopy(hparams)
                if erm_args.weak_erm:
                    erm_hparams = apply_weak_erm_hparams(erm_hparams)
                erm_res, _ = train(
                    [tgt], args=erm_args, hparams=erm_hparams, n_steps=n_steps,
                    checkpoint_freq=checkpoint_freq, logger=logger, writer=writer
                )
                key = "test_out"
                main_acc = float(res.get(key, np.mean(list(res.values()))))
                erm_acc = float(erm_res.get(key, np.mean(list(erm_res.values()))))
                rel_drop = (erm_acc - main_acc) / max(erm_acc, 1e-12)
                combo_rows.append((srcs, tgt, main_acc, erm_acc, rel_drop))
                all_records.append(records)
    else:
        if args.dataset == "DomainNet" and args.source_envs is not None and args.target_env is not None:
            # Keep original target index here; get_dataset() remaps it internally
            # when filtering DomainNet with selected_envs=source_envs+[target_env].
            args.test_envs = [[args.target_env]]
            logger.info(f"Target test envs = {args.test_envs} (DomainNet custom split)")
        for test_env in args.test_envs:
            res, records = train(
                test_env,
                args=args,
                hparams=hparams,
                n_steps=n_steps,
                checkpoint_freq=checkpoint_freq,
                logger=logger,
                writer=writer,
            )
            all_records.append(records)
            for k, v in res.items():
                results[k].append(v)

    # log summary table
    logger.info("=== Summary ===")
    logger.info(f"Command: {' '.join(sys.argv)}")
    logger.info("Unique name: %s" % args.unique_name)
    logger.info("Out path: %s" % args.out_dir)
    logger.info("Algorithm: %s" % args.algorithm)
    logger.info("Dataset: %s" % args.dataset)

    if run_all_domainnet_auto_sweep:
        erm_label = "ERM-weak" if args.erm_baseline == "weak" else "ERM"
        source_count = args.domainnet_auto_source_count
        combo_table = PrettyTable([f"Sources({source_count})", "Target", "Algo", erm_label, f"RelDrop(vs {erm_label})"])
        for srcs, tgt, main_acc, erm_acc, rel_drop in combo_rows:
            src_names = ",".join([dataset.environments[i] for i in srcs])
            tgt_name = dataset.environments[tgt]
            combo_table.add_row(
                [src_names, tgt_name, f"{main_acc:.3%}", f"{erm_acc:.3%}", f"{rel_drop:.3%}"]
            )
        avg_algo = np.mean([r[2] for r in combo_rows]) if combo_rows else 0.0
        avg_erm = np.mean([r[3] for r in combo_rows]) if combo_rows else 0.0
        avg_rel = np.mean([r[4] for r in combo_rows]) if combo_rows else 0.0
        combo_table.add_row(["AVG", "ALL", f"{avg_algo:.3%}", f"{avg_erm:.3%}", f"{avg_rel:.3%}"])
        logger.nofmt(combo_table)
    else:
        max_metrics = max((len(v) for v in results.values()), default=0)
        env_headers = [f"env{i}" for i in range(max_metrics)]
        table = PrettyTable(["Selection"] + env_headers + ["Avg."])
        for key, values in results.items():
            avg = np.mean(values) if len(values) else 0.0
            row = [f"{acc:.3%}" for acc in values]
            row += ["-"] * (max_metrics - len(row))
            row.append(f"{avg:.3%}")
            table.add_row([key] + row)
        logger.nofmt(table)


if __name__ == "__main__":
    main()

