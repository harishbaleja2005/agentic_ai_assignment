# Random Forest Ensemble Learning
Random Forest builds an ensemble of decorrelated decision trees using bootstrap aggregating.
At each split, only a random subset of features is considered to reduce variance.
Out-of-bag (OOB) samples provide an unbiased internal validation score during training.
Feature importance can be measured via mean decrease in impurity or permutation shuffling.
Setting random_state ensures reproducible tree splits across experiments.
