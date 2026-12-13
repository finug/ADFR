# Source data and dependencies

## NF-UNSW-NB15-v3

The source dataset is distributed by the University of Queensland. Its persistent identifier is [10.48610/6E0EDA1](https://doi.org/10.48610/6E0EDA1). The [publisher portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) provides the download and recommended research citation: Luay et al., *Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems*, arXiv:2503.04404.

The dataset record identifies **UQ General Usage Terms and Conditions for data publishing in eSpace**, linked at [the publisher's terms page](https://guides.library.uq.edu.au/deposit_your_data/terms_and_conditions). No replacement licence for the source dataset is granted by this repository.

The source CSV, feature records, IP addresses, packets, and original label column are not included. Reference files contain retained model outputs, study row positions and label-identity hashes. Model weights were fitted using the source data; the dataset attribution remains relevant to their provenance.

## Runtime libraries

The implementation calls NumPy, pandas, PyTorch, scikit-learn, and LightGBM. These libraries are obtained separately through their package distributions; their source code and installed environments are not bundled here. Their respective licences remain applicable. CUDA installations should follow the [official PyTorch version-specific instructions](https://pytorch.org/get-started/previous-versions/).
