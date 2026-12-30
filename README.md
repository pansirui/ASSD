<h1 align="center">Amortized Self-Supervised Learning for Deblending of Simultaneous-Source Seismic Data</h1>

<p align="center">
  <a href="#seismic-blending">Blending</a> &nbsp; &middot; &nbsp;
  <a href="#method">Method</a> &nbsp; &middot; &nbsp;
  <a href="#synthetic-training-data">Synthetic data</a> &nbsp; &middot; &nbsp;
  <a href="#pretrained-models">Pretrained models</a> &nbsp; &middot; &nbsp;
  <a href="#inference">Inference</a> &nbsp; &middot; &nbsp;
  <a href="#training">Training</a>
</p>

ASSD learns to separate overlapping seismic wavefields from unlabeled blended records.
Once trained, the network deblends a new observation in a single forward pass
without optimizing its parameters at test time.

## Seismic blending

![Figure 2. Wavefields from shots 142 to 144 and blending at receiver channel 60](figures/fig2.png)

**Blending and pseudo-deblending.** At each receiver, traces from different
shots are shifted according to their firing times and summed into a continuous
record. The adjoint operator extracts the recording window for shot 143, which
still contains energy from shots 142 and 144.

## Method

![Figure 3. Self-supervised training, inference, and the unrolled deblending network](figures/fig3.png)

**ASSD overview.** The network takes a pseudoinverse reconstruction as input.
During training, a cyclic shift along the shot axis turns the first estimate into
a pseudo-target. We reblend this target and apply the same network to the new
pseudoinverse reconstruction. The loss compares the second estimate with the
pseudo-target. Each stage combines a hybrid multiscale proximal network (HMPN)
with a data-consistency (DC) projection.

## Synthetic training data

![Random velocity models, acoustic modeling, receiver sampling, and firing-time distributions](figures/fig6.png)

**Data generation.** We simulate acoustic wave propagation in randomly
folded and faulted velocity models using Ricker wavelets. We sample each wavefield
at the receivers and blend the resulting traces using a randomized firing schedule.
The histograms summarize the firing intervals across 500 training records for
each acquisition geometry.

The synthetic training datasets are available from the authors upon request. Please contact [pansr24@mails.jlu.edu.cn](mailto:pansr24@mails.jlu.edu.cn) to obtain them.

## Pretrained models

Each checkpoint contains the network weights from the final training epoch.
SNR is measured over the full test volume.

| Dataset | Profile | Epoch | SNR (dB) | Weights |
|:---|:---|---:|---:|:---|
| Marmousi-II | `marmousi` | 70 | 34.61 | [marmousi.pt](weights/marmousi.pt) |
| SEAM Phase I | `seam` | 70 | 20.82 | [seam.pt](weights/seam.pt) |
| Mobil AVO | `mobil` | 110 | 25.49 | [mobil.pt](weights/mobil.pt) |

## Installation

Use Python 3.10 or later. For GPU acceleration, install a CUDA-enabled build of
[PyTorch](https://pytorch.org/get-started/locally/) first.

```bash
python -m pip install -r requirements.txt
```

## Inference

Run the following commands from the repository root. Supply your own records
using the tensor format below. Datasets are not included.

```bash
python infer.py --profile marmousi --input data/marmousi/observed.pt --output runs/marmousi.pt
python infer.py --profile seam --input data/seam/observed.pt --output runs/seam.pt
python infer.py --profile mobil --input data/mobil/observed.pt --output runs/mobil.pt
```

The profile selects the corresponding weights and trace length. Use `--weights`
to specify a different ASSD checkpoint or `--device cuda:0` to select a GPU.
Choose a new output file for each run.

### Record format

Each input is a PyTorch dictionary saved with `torch.save`. Shot starts are
zero-based sample indices on the continuous timeline, listed in shot order.

| Key | Type | Shape |
|:---|:---|:---|
| `observed` (or `continuous`) | float32 | receivers &times; continuous samples |
| `shot_starts` (or `dithers`) | int64 | shots |

The output contains `prediction_crg` in **receiver &times; shot &times; time**
order and the original `shot_starts`. To compute SNR, pass
`--reference data/mobil/reference_clean.pt` for the Mobil AVO example.
The reference file must contain `clean` in **shot &times; receiver &times; time** order.

## Training

Train a separate network for each acquisition geometry. Place the unlabeled
records in the input directory as `measurement_000000.pt`, `measurement_000001.pt`,
and so on, using the same record format as above.

```bash
python train.py --profile mobil --input data/mobil/train --output runs/mobil_trained.pt
```

The default epoch counts are listed under [Pretrained models](#pretrained-models).
To train on another dataset, change the profile and both paths together.

## Test Datasets

The test datasets (Marmousi-II, SEAM Phase I, and Mobil AVO) are available on [Google Drive](https://drive.google.com/drive/folders/1dmqDBCVbtocsXmA7UTAqaBzXEEXaskJ8?usp=sharing).

Please download the datasets and place them in the `data/` directory.

## Contact

If you have any questions, please feel free to contact me at [pansr24@mails.jlu.edu.cn](mailto:pansr24@mails.jlu.edu.cn).
