# Shared data

The repository includes `data/synthetic_1000x2000.npz` for development. To regenerate a copy under `data/local/`, install NumPy and run the following from the repository root:

```shell
python -m pip install numpy
python data/prepare_data.py synthetic
```

`synthetic_1000x2000.npz` is a reproducible development fixture. Its ratings are generated from random user and movie factors, user and movie offsets, and noise. It has 1,000 users, 2,000 movies, 27,770 integer ratings (1–5), and at least one training rating per movie. Use the fixture to test pipeline behavior. Its results measure performance on simulated data.

## Local research sample

The course describes roughly 1,000 users and 2,000 candidate movies, with about 5–50 ratings per historical user and about 10 initial ratings per new user. Of the existing Netflix Prize samples for this project, the preselected `sparse_01` is the primary local sample. It has 28,413 observed entries and 5–50 ratings per user. Training uses 700 users with 16,642 ratings (median 24.5 per user). Validation and test each use 150 different users with 10 hidden targets per user. There are 2,000 candidate columns, of which 1,254 have at least one rating in the full sample and 1,059 have training ratings. Validation and test inputs and targets use training-covered movies. The sample, including the empty movie columns, is distinct from the 40,877-rating file discussed in the group write-up.

To convert a locally available copy of the original project subset, run:

```shell
python data/prepare_data.py convert "/path/to/code/data/experiments/sparse_01"
```

The source needs `manifest.json`, `user_groups.csv`, `sample_ratings.csv`, `train.csv`, and the validation/test `*_support_5.csv`, `*_support_10.csv`, `*_support_20.csv` and `*_targets.csv` files. The converter also works with the existing `sparse_02` and `sparse_03` replicates. Outputs go under `data/local/`, which Git ignores. The Netflix Prize source README requires separate permission for redistribution. Keep source files and Netflix-derived arrays out of Git.

## NPZ layout

Load with `numpy.load(path, allow_pickle=False)`. Matrices are `float32` with aligned 1,000 × 2,000 dimensions. A missing entry is `NaN`. Row and column positions are zero-based. No original IDs or dates are included in the NPZ.

| Key | Use |
| --- | --- |
| `train` | Fit shared model parameters using finite ratings |
| `validation_support_5`, `validation_support_10`, `validation_support_20` | Fit each validation user's preferences using that many visible ratings |
| `test_support_5`, `test_support_10`, `test_support_20` | Same interface for final test users |
| `validation_targets`, `test_targets` | Score predictions at finite entries only. Keep these out of model inputs |
| `user_split` | Row labels: 0 = train, 1 = validation, 2 = test |
| `train_movie_mask` | Boolean mask of movies with at least one training rating |

The three support sizes are nested, with the same hidden targets at every size. Use 10 visible ratings for the primary comparison. Use the training movie mask as the common candidate set for methods that need movie parameters learned from ratings.
