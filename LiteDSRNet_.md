# LiteDSR-Net Reviewer Tests (GPU-First)

This repository contains the GPU-first Jupyter notebook used for reviewer-oriented experiments for the manuscript **“An Adaptive Audio-Based Transformer Model with Acoustic Feature Enhancement for Dysarthric Speech Recognition.”** The notebook is designed to run neural training and batched log-Mel spectrogram extraction on CUDA when a compatible GPU environment is available. Audio decoding and voice activity/silence detection remain CPU operations.

## Repository contents

- `LiteDSRNet_Reviewer_Tests_GPU.ipynb` — reviewer-test workflow notebook. Saved notebook outputs have been cleared; code cells and Markdown instructions are retained.

The uploaded `-checkpoint.ipynb` was an autosaved copy with the same code, so it is not included separately.

## Dataset and artifacts

The UA-Speech audio dataset, manifests, trained model checkpoints, and generated results are not included. Obtain the dataset and any required model artifacts through their authorized sources and keep them outside this repository unless their terms and the journal's requirements allow redistribution. The notebook searches for the UA-Speech manifest under the project folder and its parent folders; a commented manual override points to `data/ua_speech_manifest_with_split.csv`.

## Environment

Use a Python environment with CUDA-enabled PyTorch and a compatible NVIDIA driver for the GPU training cells. The notebook imports PyTorch, NumPy, pandas, Matplotlib, librosa, SoundFile, scikit-learn, and tqdm. Install a PyTorch/torchvision build compatible with your CUDA setup, then install the other required packages with pip.

## Running

1. Open the notebook in Jupyter from the repository root.
2. In Cell 1, check the run settings, including GPU requirement, output folder, seeds, folds, and experiment flags. Full reviewer runs are compute-intensive; use the notebook's smoke-test setting first when checking a new environment.
3. Place or point the notebook to the authorized UA-Speech manifest and audio files. The audio paths in the manifest must resolve on your machine.
4. Run Cells 1–9 in order, then follow the recommended run order documented in the final Markdown cell for negative controls, GPU variants, statistics, and paper-ready tables.

The notebook writes checkpoints, logs, predictions, and metrics to the local `outputs/` folder. These generated artifacts are not committed by this repository.

## Reproducibility

The notebook records seeds and uses grouped cross-validation settings. Exact reproduction also depends on the dataset version and manifest, package versions, CUDA/PyTorch versions, GPU, and all experiment settings. Confirm these details against the manuscript before sharing the repository link.

## Citation

Please cite the associated manuscript after publication. Add the final bibliographic reference and DOI here when available.
