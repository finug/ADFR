# Frozen inference: tested backends

The reference comparison covers the original seed-42 development study: three outer folds, seven neural configurations and one weighted LightGBM comparator per fold. This is frozen inference, with no training, calibration or threshold changes.

## CUDA reference replay

All 24 arm-fold comparisons reproduce the retained categorical predictions exactly: 15,138,712 prediction cells, zero mismatches. All attack-score arrays and the full model's multiplier arrays are bitwise equal. All 288 checks of macro-F1, Benign false-positive rate and class recalls match the original metric tables. The fixed continuous-output criterion also passes. Neural inference used NVIDIA GeForce RTX 4060 Laptop GPU; LightGBM inference remained on CPU.

This result was also confirmed after installing the dependencies in an isolated Windows Python 3.13 environment, using the included reference arrays and the bundle's evaluation script. The installed package versions are recorded in `requirements-lock.txt`.

The tested environment uses Python 3.13.9, NumPy 2.4.6, pandas 2.3.3, PyTorch 2.11.0+cu128, and LightGBM 4.6.0. Deterministic algorithms and CUBLAS workspace `:4096:8` are enabled, float32 matrix precision is `highest`, CUDA matmul TF32 is disabled, and cuDNN TF32 is enabled. These are the recorded numerical settings, not a guarantee of bitwise equality on every GPU or software build.

## CPU behaviour

The complete CPU evaluation preserves all 15,138,712 categorical predictions and all 288 checked metrics: macro-F1, Benign false-positive rate and ten class recalls across 24 arm-fold comparisons. Full-model multipliers meet the declared tolerance. The residual-only control has 221 attack scores outside tolerance among 1,892,339 assessed rows; its maximum absolute difference is 0.00005829334259033203. The strict joint CPU comparison therefore does not pass, despite unchanged categorical results.

The continuous tolerance remains absolute 1e-6 plus relative 1e-5. It was not widened. A changed numerical backend must be evaluated rather than assumed equivalent.

## Diagnostic evidence

At fixed two CPU threads, NumPy 2.3.4 and 2.4.6 yield identical checked preprocessing, residual, context, and model outputs. Changing from two to four CPU threads changes some residual/output bits but leaves prediction mismatches, tolerance-exceedance counts and maximum score differences unchanged in the tested four-arm, three-fold comparison.

The detailed stage trace covers fold 1. Its full preprocessing arrays are identical on CPU and CUDA. In the first original autoencoder batch, the first observed difference appears in the second Linear layer (24 to 12 units); the maximum difference at that layer is 0.0000019073486328125. Differences propagate through reconstruction, residual normalization, gate and scores. Swapping context and classifier backend across all 630,780 fold-1 rows locates the tolerance failure in the upstream residual-context path: CUDA context with a CPU classifier has zero score-tolerance violations, whereas CPU context with a CUDA classifier has 122. This is a numerical backend effect in the tested implementation, not evidence of changed weights or improved scientific performance.

Checkpoint weights, preprocessing states and model definitions are provided with checksums. Numerical settings are recorded in each evaluation output. Exact replay is bounded to the tested environment; it is not a universal cross-device guarantee. Other manuscript studies are outside this bundle.
