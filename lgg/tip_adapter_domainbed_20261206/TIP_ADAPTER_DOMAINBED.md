# Tip-Adapter / Tip-Adapter-F DomainBed reproduction

Upstream: https://github.com/gaopengcuhk/Tip-Adapter
Pinned upstream commit: d0e2d6f8c5feb8b6ce937b757810761f7155d4d5.
The complete upstream archive is stored outside the code checkout at `../../upstream`.
The upstream main.py, utils.py and configs/imagenet.yaml are also vendored for audit.

Base integration: CLIP-Adapter branch feature/clip-dg-baselines-20261122,
commit d73eb27bf972f54837cca7feb47d4b395bdc150d. Original files are unchanged.

## Data protocol

Call the existing domainbed.datasets.get_dataset, CLIPZeroShot preprocessing marker,
SourceSamples, InfiniteDataLoader, fold_seed, loader_generator and preserve_training_rng.
Read original CLIPAdapter config.json for every dataset/target/trial. Verify all split
index hashes, class order, source identities and training seeds before using images.
Training seed is seed_hash(1, trial_seed, dataset, target_env); split seeds are
seed_hash(trial_seed, env_i). These are the *CLIP-Adapter* seeds, which need not match
separately implemented historical CIPT sweep seeds.

All source-in samples enter the cache exactly once each, including the tail batch.
No validation or target images enter the cache. Cache values remain one-hot per sample,
without balancing, prototype reduction, shot limits or normalization by class counts.

Both methods use source-out equal-domain mean accuracy for selection. Target features
are first requested after that method's source selection is sealed in a JSON artifact.
Target results never choose checkpoints, hyperparameters, budgets or retry behavior.
The paper metric is test_out. IID/test_in is separately reported.

## Upstream core and necessary differences

Directly call upstream utils.clip_classifier and utils.build_cache_model.
Preserve mean of raw visual embeddings across ten cache passes, then normalize; retain
the upstream exponential affinity, scale-100 CLIP logits and residual sum. Tip-F trains
only a bias-free Linear weight initialized from cache_keys.T. No key renormalization is
performed after optimizer steps. Original one-hot values and text classifier are buffers.

1. Full source-in datasets replace official 16-shot selection, per the requested DG protocol.
2. The original CLIPAdapter training/evaluation transform is deterministic clip_basic.
   It is retained instead of introducing upstream RandomResizedCrop/HorizontalFlip.
   The exact unmodified upstream ten-pass averaging function replays frozen features
   of these deterministic images; only one expensive CLIP encoding per source image
   is needed. This is equivalent to ten passes under this preprocessing, and is not
   ten independently random augmentations. No extra augmentation is claimed.
3. FP32 CLIP/cache/keys follow CLIPAdapter's precision rather than upstream FP16.
   One-hot values are converted to FP32 to match keys, without changing their values.
4. Use the generic upstream configs/imagenet.yaml grid for all four DG datasets,
   because the upstream repository has no PACS/VLCS/OfficeHome/Terra configurations:
   search_scale=[7,3], search_step=[200,20], initial beta=1, alpha=1.17,
   augment_epoch=10. Backbone is overridden to the requested ViT-B/16.
   Grid values and strict earliest tie order are unchanged. Only source validation
   enters search; the search grid is never chosen using target-domain performance.
5. Tip-F AdamW lr=.001, eps=1e-4, betas=(.9,.999), default weight_decay=.01.
   These are upstream optimizer settings, not CLIPAdapter's Adam .0003/.0005 or
   CIPT's Adam 2e-5. CosineAnnealingLR T_max=5001, no warmup.
6. Follow CLIPAdapter's update budget: 5001 updates, 32 samples from each of three
   source domains per update, check=300, evaluations after updates at steps
   0,300,...,4800,5000. workers=2, eval workers=0, feature batch=32, eval batch=64.
   This explicitly differs from upstream 20 epochs / batch256 / shuffled epoch loader.
7. Upstream main.run_tip_adapter_F selects a checkpoint using test accuracy and reports
   max(test-before-search,test-after-search). Both behaviors are replaced: select the
   earliest highest *source-out* checkpoint at the fixed initial alpha/beta, then run
   upstream's alpha/beta grid on source-out for those selected keys. Report target once
   with the final source-selected alpha/beta. This avoids target oracle selection.
8. Source validation is an equal mean over three domains, matching CLIPAdapter, rather
   than a sample-count-weighted pooled accuracy. Chunking affinity and broadcasting
   alpha are algebraically equivalent accelerations; smoke tests compare raw logits,
   gradients, an AdamW update and actual upstream search_hp on balanced source subsets.

No E/S, CondCov, RD, MCC, contrastive objective, SWAD or target adaptation is present.
No full CLIP or adapter checkpoints are saved. Necessary per-fold immutable cache files
are retained. A partially completed fold without optimizer state is rerun in a new
attempt; logs are archived. Completed compatible method results are reused.

## Execution and artifacts

Run from this directory using /home/ai/lgg/envs/lgg/bin/python:

    python -B -u tip_queue.py

Persistent tmux session: tip_adapter_domainbed_20261206.
GPU0 lane: PACS then OfficeHome; GPU1 lane: VLCS then TerraIncognita.
Each lane processes four targets serially per dataset, first trial_seed=1. Both lanes
must complete and validate all 32 seed-1 method results before seeds 2 and 3 begin.
Gate every fold on GPU free >10 GiB and system MemAvailable >10 GiB. No other job is
terminated or reconfigured. A two-fold smoke audit (PACS on GPU0, VLCS on GPU1) must
pass before its lane enters formal work. An unrecoverable error pauses that lane.

Output root: /home/ai/lgg/results/tip_adapter_domainbed_20261206.
Formal layout: formal/{TipAdapter,TipAdapterF}/DATASET/envN/trialN/.
Shared immutable features: shared/DATASET/envN/trialN/.
Logs/resources: logs/{smoke,formal}/DATASET/envN/trialN/.
Each result records alpha/beta, seeds, split hashes, cache dimensions, parameter count,
source selection, target metrics, elapsed time and peak memory. The source selection
JSON is saved before target features are loaded. Console logs cover both methods.

Summary: all_results.csv, dataset_by_trial.csv, dataset_mean_std.csv, completion.json.
Per-trial means average four target domains; the final Mean and sample Std are computed
across three per-trial means, exactly as CLIPAdapter. Missing folds never become a
completed aggregate. There are 96 planned method-target-seed results.
