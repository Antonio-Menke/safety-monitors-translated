"""intentlab: reuse one linear safety-behaviour detector on another model or language, without new labels.

Modules
-------
config         paths (cache and data roots)
metrics        AUROC, TPR at 5% FPR, prompt bootstrap
transfer       the method as plain numpy functions: fit_translator, move, train_detector, rebuilt_detector, label_curve, thresholds
transfer_data  cached reads -> arrays for transfer (behaviour_task, pool_arrays)
suite          behaviour YAML loading, validation, table converters, unlabelled pools, cached activation reads, detect check
"""
__version__ = "0.1.0"
