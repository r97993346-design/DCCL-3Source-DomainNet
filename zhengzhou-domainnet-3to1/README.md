# Zhengzhou DomainNet 3→1, trial_seed=1

Completed 15,000 updates per method. Source domains: Clipart, Painting, Sketch. Target: full Real (175,327 images), evaluated once per source-selected checkpoint. This run did not define Real Test In/Test Out subsets.

| Method | Source Val | Selected update | Full Real accuracy | Errors |
|---|---:|---:|---:|---:|
| ERM | 66.7263% | 15000 | 58.6196% | 72551 |
| PEGO | 78.8714% | 13000 | 79.5770% | 35807 |

Relative error reduction on full Real: 50.6458% (strictly greater than 10%). Subset-specific reductions are unavailable.

The archive contains the server logs, effective configs, result JSON, shared split indices and the exact launch scripts. Both methods pinned code commit 6266ccbc567fd686d2e1a8ea5f12e5043fcda57e. The checked-out branch was main. PEGO upstream commit: fb8700b4b92b0db168e1fb56b54d1631026c4f11.
