# ADFR: benign-reference feature reweighting

Code, trained models, preprocessing configurations, and evaluation scripts for the **original seed-42 development comparison** reported in *Benign-reference feature reweighting for intrusion detection: neural benefits and empirical limits*, by Fifto Nugroho, Hadhrami Ab. Ghani, and Nor Alina Ismail.

The evaluation scripts use the provided trained models without retraining.

ADFR uses a Benign-trained autoencoder to form featurewise residual context. A gate combines this context with current continuous features and learns bounded multipliers around one. It modulates 36 continuous coordinates; 13 numeric-coded coordinates bypass modulation. All 49 inputs receive training-derived preprocessing.

## Scope and contents

The bundle contains the original checkpoints for three outer folds: three autoencoders, 21 neural classifiers, and three LightGBM boosters. It also includes preprocessing states, residual normalizers, selected configurations, model-output reference arrays, numerical results, and an inference-only evaluator.

This comparison assesses 1,892,339 development rows once each per configuration. The separate 32-seed replication, external-source study, and nine-input loopback replay reported in the manuscript are outside this bundle. The 188-session ADFR-IoTFlow HTTP dataset is a separate resource.

| Location | Contents |
|---|---|
| `src/` | Model definitions and frozen preprocessing functions |
| `models/outer_fold_1` to `outer_fold_3` | Original checkpoints and per-fold states/configurations |
| `config/` | Ordered input schema, class names, benchmark identity |
| `reference/` | Fold row positions, retained model outputs, and label-identity hashes |
| `results/` | Original fold metrics, class metrics, and recorded runtimes |
| `docs/frozen_inference_comparison.md` | Tested numerical behaviour on CPU and CUDA |
| `THIRD_PARTY_NOTICES.md` | Dataset provenance and dependency attribution |
| `SHA256SUMS.txt` | Distributed payload checksums |

The reference arrays contain the study's predictions, attack scores and full-model multipliers. Source feature rows and the dataset's label column are not redistributed. Labels are read from the user-supplied source CSV and checked against frozen hashes.

## Source dataset

Obtain **NF-UNSW-NB15-v3** from its [University of Queensland dataset record](https://doi.org/10.48610/6E0EDA1), also linked from the [NetFlow dataset portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/). Extract `NF-UNSW-NB15-v3.csv` from the publisher's archive. Retain the publisher's citation and usage terms.

The evaluator requires this exact CSV SHA-256; reformatted, filtered or reordered CSVs are rejected:

```text
4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5
```

Row positions are zero-based data-row indices, excluding the header. The ordered schema is in `config/benchmark.json`; it contains the 49 evaluated predictors rather than every field in the source CSV.

## Install and evaluate

The reference arrays are stored directly in Git. Standard cloning retrieves every required reference file; no separate reference download is needed. Run `verify_files.py` before evaluation to check the complete payload.

Use Python 3.13. The recorded CUDA environment uses PyTorch 2.11.0+cu128. The following Windows PowerShell commands follow the [official PyTorch installation archive](https://pytorch.org/get-started/previous-versions/) for CUDA 12.8:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe verify_files.py
.\.venv\Scripts\python.exe evaluate.py --dataset "/path/to/NF-UNSW-NB15-v3.csv" --output "/path/to/new-evaluation-output" --device cuda
```

Replace the example paths with actual paths. On Linux/macOS, the virtual-environment executable is `.venv/bin/python`; execution on those operating systems has not been verified here. The output directory must not already exist. The included reference folder is used automatically; `--reference` can select an explicitly supplied alternative.

`requirements.txt` lists the direct dependencies; `requirements-lock.txt` records the complete installed package versions used for the isolated environment check. An alternative reference directory must contain byte-identical copies of the distributed reference files.

Evaluation reads the source CSV into memory. A prefix check limits classifier evaluation, while the complete source data and full-fold residual context are still loaded.

For an 8,192-row prefix check of fold 1, add `--folds 1 --max-rows 8192`. This is not a complete benchmark replay. Full-fold residual context is still computed so the shuffled-residual control retains its original donor order.

Use `--device cpu` for CPU inference. The tested CPU run reproduces categorical predictions and reported metrics, while some residual-only attack scores exceed the fixed tolerance. CUDA is the recorded reference backend. The strict comparison requires exact predictions and continuous-output agreement within absolute 1e-6 plus relative 1e-5. A nonzero exit code denotes a failed joint comparison; `summary.json` distinguishes categorical agreement from numerical-score differences. Tolerances are not adjusted automatically.

The evaluator loads frozen states. It does not estimate preprocessing from assessment data, fit models, select thresholds, or change source data. The residual normalizers and preprocessors were reconstructed from original training partitions and verified through retained-output replay; they are not claimed to be originally serialized training states.

## Results and interpretation

Original mean-fold macro-F1 was approximately 0.4964 for the full gate, 0.4705 for the identity neural control, and 0.6630 for weighted LightGBM. These findings support a neural pipeline improvement within this protocol. They do not establish ADFR superiority over LightGBM or isolate residual conditioning from differences in selected recipes. Consult class recall and Benign false positives alongside aggregate metrics.

Recorded runtimes describe the original experiment, not guaranteed performance on another device. Frozen inference does not reproduce training or certify deployment performance. The tested numerical settings and device coverage are documented in `docs/frozen_inference_comparison.md`.

## License and citation

The first-party source code, documentation, checkpoint weights and author-produced model outputs are distributed under the [MIT License](LICENSE), copyright 2026 Fifto Nugroho. Cite the accompanying research by all three authors using `CITATION.cff`.

The source dataset and separately installed libraries retain their own terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
