# Data

| Dataset | Location | Shipped? | Source / licence |
| --- | --- | --- | --- |
| Adult | `experiment_data_adult/{train,test}_{0..4}.csv` | yes | Five fixed 80/20 splits with age decade, education years, income and gender. Becker and Kohavi, [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). |
| COMPAS | `experiment_data_compass/{train,test}_{0..4}.csv` | yes | Five fixed splits with race, age category, charge degree, priors count, and the target `is_recid`. The training and test folds have 4,222 and 1,056 records. [ProPublica analysis data](https://github.com/propublica/compas-analysis) |
| Bank | `experiment_data_bank/bank/bank-full.csv` | yes | The original file and its description. Moro, Rita, and Cortez, [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). |
| ACSOccupation, ACSOccupation-Large | `2018/1-Year/psam_p*.csv` | no (1.2 GB) | 2018 ACS 1-Year PUMS person files (U.S. Census Bureau), downloaded automatically by `folktables` on first use, or in advance with `python data/download_acs.py` |
| CelebA | `celeba_raw/` | no (1.4 GB images) | CelebA (non-commercial research licence). See below |

The first column of each Adult and COMPAS split is a file-local row number. The models use the remaining columns. The loaders (`paperrepro/data.py`, `paperrepro/_orig_acs_loader_*.py`) read from this folder. Set
`PAPERREPRO_DATA` (Adult, COMPAS, Bank) or `PAPERREPRO_ACS_ROOT` (ACS) to use another location.

## CelebA

1. Download `img_align_celeba.zip` and `list_attr_celeba.txt` from the official CelebA page
   (<https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>) into `data/celeba_raw/celeba/img_align_celeba.zip` and
   `data/celeba_raw/list_attr_celeba.txt`. The script checks the official MD5 checksums.
2. Compute the frozen ImageNet ResNet18 embeddings (512-d) and the Y-stratified 5-fold split (seed 42):

       python tools/prepare_celeba_original.py --root data/celeba_raw --cache data/celeba_raw/celeba_original_resnet18.npz

   This needs `torchvision` and downloads the ResNet18 `IMAGENET1K_V1` weights. On the reference machine the
   embeddings were computed on an Apple-silicon GPU (MPS); the resulting cache had SHA-256
   `5baa7d3626dfdbef97aab1a440f7953c9c2231c5b117f6c9c2db307a49b75fbd`. Embeddings computed on a CPU can differ in the
   last bits, which propagates into small differences of the CelebA results.
