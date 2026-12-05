# Math 514 Project 3: The Netflix Problem

Predict a new user's movie ratings using roughly ten ratings supplied by that user and a model trained on historical users.

| Directory | Approach |
| --- | --- |
| [data](data/) | Shared data, preparation and evaluation splits |
| [method1](method1/) | Nearest neighbors |
| [method2](method2/) | Least squares on movie features |
| [method3](method3/) | Fill missing entries, then apply truncated SVD |
| [method4](method4/) | Iterative SVD / matrix completion |
| [method5](method5/) | Fit a regularized matrix factorization on observed ratings |
| [method6](method6/) | Clustering and grouping |

For comparisons, fit on the same training users and use each held-out user's support ratings as input. Choose hyperparameters on validation targets. Compare final methods on the same test targets using RMSE in the original rating units.
