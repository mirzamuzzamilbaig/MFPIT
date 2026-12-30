# MFPIT: Multimodal Flood Physics-Regularized Transformer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](requirements.txt)

Code for a proof-of-concept study on annual surface-water mapping in the Indus Delta region, Pakistan. MFPIT reads 12 months of optical, radar, terrain and climate data on a 1 km grid and gives one water-probability map per year. A surrogate water-balance term can be switched on and off.

> **IEEE Preprint Notice (IEEE PSPB Operations Manual, Section 8.1.9B):** *This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible.*

## Which code to use

- **`revision/` is the current code.** It produced all results in the revised paper.
- **`models/` and `figures/` belong to the first submission and are kept for the record only.** Their results are withdrawn, for these reasons:
  - The labels counted the JRC class "not water" as water, and 2022-2023 used a copy of the 2021 map.
  - Rasters were read with rows and columns swapped.
  - The networks with and without the physics term were trained for different numbers of epochs.

## Results

Intersection over union (IoU), mean of three runs. Training 2001-2017, validation 2018-2019. The JRC occurrence layer is never an input. The 2022 flood is scored against the independent Sentinel-1 flood map of Roth et al. (2023), doi [10.48436/zvvmh-nan78](https://doi.org/10.48436/zvvmh-nan78).

| Method | 2020 | 2021 | 2022 flood, all water |
| :--- | :---: | :---: | :---: |
| Last year's map | 0.888 | 0.858 | 0.520 |
| Climatology | 0.829 | 0.865 | 0.499 |
| Random forest | 0.854 | 0.881 | 0.711 |
| Gradient boosting | 0.827 | 0.853 | 0.695 |
| U-Net | 0.841 | 0.867 | 0.703 |
| CNN-LSTM | 0.708 | 0.776 | 0.496 |
| MFPIT without skip connections, no physics term | 0.800 | 0.847 | 0.602 |
| MFPIT, no physics term | 0.854 | 0.883 | 0.613 |
| MFPIT, auxiliary term | 0.856 | 0.876 | 0.581 |
| MFPIT, coupled term | 0.845 | 0.874 | 0.590 |

The physics terms bring no measurable gain. In a run chosen after the 2022 scores were known, MFPIT retrained without year-specific climate reaches 0.701 in 2022 (`revision/CLIMATE_TEST_PLAN.md`).

## How to run

```bash
pip install -r requirements.txt

# data: export from Google Earth Engine with your own account, then sort the files
python gee/gee_data_extractor.py --dataset static
python gee/gee_data_extractor.py --dataset all --years 2001 2022
python revision/organise.py --src Downloads --raw data/raw

# labels from the 30 m JRC yearly maps, then the yearly data files
python revision/labels.py --tiles DIR --extent extent.tif --grid any_raw_raster.tif --out data/raw/labels_30m.npz
python revision/data.py --raw data/raw --out data/revised --years 2001 2022

# one network and one seed; repeat for seeds 0, 1, 2
python revision/run.py --model mfpit --fusion skip --physics none --seed 0      # also: --physics aux | coupled
python revision/run.py --model mfpit --fusion concat --physics none --seed 0    # without skip connections
python revision/run.py --model unet --seed 0                                    # also: --model cnnlstm

# scores
python revision/evaluate.py --data data/revised --results revision/results --flood reference_2022_1km.tif
```

Each script in `revision/` explains its purpose and inputs at the top. The input data are public and are not stored here.

## License

MIT, see [LICENSE](LICENSE).

## ✍️ Citation

If you find this codebase or research useful, please cite our paper:

```bibtex
@article{muzzamil2026integrating,
  title={Integrating Multimodal Earth Observations and Hydrological Regularization for Spatiotemporal Wetland Water Mapping in the Indus Delta: A Proof-of-Concept Study},
  author={Muzzamil, Mirza Muhammad},
  journal={IEEE Access},
  note={Under Review},
  year={2026}
}
```
