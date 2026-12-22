"""The implementation the numbered steps use: data, models, tuning, evaluation, run plumbing.

Nothing here is a step of the pipeline, which is why none of it carries a step number. The steps
live one folder up, in the order they run; this package is what they call. Split out so that opening
``app/training/`` shows the flow and nothing else (user decision, 2026-12-22).

    dataset.py     FASTA -> features table, the species grouping, the split, the subsampling
    models.py      the three candidates and their hyper-parameter grids
    tuning.py      the cross-validated search, the refit, the out-of-fold cutoffs
    evaluation.py  metrics, including the per-species ones
    pipeline.py    one run from end to end: tune, fit, measure, save
    estimate.py    extrapolated run times
    cli.py         `python -m app.training.modules.cli`, the command every step builds arguments for
    steps.py       shared plumbing of the steps: paths, prompts, the logging tee
"""
