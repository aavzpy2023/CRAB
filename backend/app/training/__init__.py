"""Model training and comparison (XGBoost, Random Forest, SVM) on codon-frequency features."""

# The seed every stage of the paper's experiment declares: the CDS subsample, the train/test split,
# the CV folds and each estimator's own randomness. Kept here, in one place, because a seed repeated
# per module drifts: the first version of the dataset was drawn by a script that set none, so the
# 30,196 CDS it produced cannot be drawn again. Not 42, so a run of the published pipeline is never
# confused with one of that unseeded draw.
DEFAULT_SEED = 2027
