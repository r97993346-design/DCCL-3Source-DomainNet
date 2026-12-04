# DomainNet protocol audit

Previous run: /home/ai/lgg/results/domainnet_3to1_erm_pego_trial1_20261203_9tZIB6
Previous result branch: results/domainnet-3to1-erm-pego-zhengzhou-20261204
Verified protocol tree: /home/ai/lgg/results/four_datasets_rd_mcc_20261204/code/DCCL/DCCL
Verified protocol Git revision: 334240aea0513c24e2bfbd6f8736493f1f0407a1
Algorithm Git revision: 6266ccbc567fd686d2e1a8ea5f12e5043fcda57e

| Item | Previous run.py | Verified DomainBed code | Audit |
| --- | --- | --- | --- |
| Image order and classes | 46-52 | domainbed/datasets/datasets.py:208-221,244-251 | File/label manifest hashes and 345-class mapping match across all four active domains. |
| Holdout and source input ordering | 54-95 | domainbed/datasets/__init__.py:83-124,253-280 | All three source in/out memberships and out ordering match. Every source in ordering differs because the verified version groups input keys by label after splitting. Real in/out are absent in the old file. |
| Augmentation | 176-179, old algorithm tree domainbed/datasets/transforms.py:3-21 | domainbed/datasets/__init__.py:9-55 and domainbed/datasets/transforms.py:24-42 | Shared evaluation transform. Old training ColorJitter was (0.3,0.3,0.3,0.3); verified non-CIPT method path is (0.4,0.4,0.4,0.1). Native split also produces its existing extra transformed view, unused by the two unchanged methods. |
| Sampling | 172-184 | domainbed/lib/fast_data_loader.py:16-39, domainbed/trainer.py:211-223 | Both use native per-source replacement sampler semantics. Old split order, loader hash inputs, and worker seeds yield a different actual sample sequence. |
| Fold seed | 98-107, 161-167 | domainbed/trainer.py:51-79 | Old algorithm-specific fold hashes were 1516360351 and 2117414984. Per request the shared fold hash excludes the method field and retains the other validated fields. The existing DPLCLIP token is a shared loader namespace for both methods. |
| Evaluation | 136-153, 204-220, 227-244 | domainbed/evaluator.py:69-153, domainbed/trainer.py:238-261,380-381,487 | Old source selection uses the same macro and earliest-tie principle, with a different cadence and ordinary finite evaluation loaders. Old Real evaluation uses all images after selection, with no Test In/Out or native IID metric. |
| Domain IDs | 31-34 | domainbed/datasets/__init__.py:65-80 | Native optional filter reindexes; load with it disabled to preserve original IDs. Only 0,2,5 receive training loaders. Evaluation binds the same three sources and Real=4. IDs 1 and 3 are only inventoried by the native reader. |

Re-training is required. Protocol indices and ordered array/file hashes are emitted in protocol.json and splits.npz. Source in evaluation uses the native in-split transform, and source out plus both Real splits use the native evaluation transform. IID is the Real in accuracy of the earliest checkpoint attaining the highest source out macro. Full official algorithm implementations and their optimizer/loss behavior remain in the pinned algorithm tree, with no edits.

Training records use both the native zero-based checkpoint step and the number of actual completed updates. Native evaluation cadence is steps 0,1000,...,14000,14999, with exactly 15000 updates. Evaluation uses independent loaders and the native training RNG preservation context.
