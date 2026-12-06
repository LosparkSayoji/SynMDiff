<h1 align="center">
  Synchronous Multi-view Neural Diffusion
</h1>

<p align="center">
  <a href="https://dl.acm.org/doi/10.1145/3767308.3835714"><img src="https://img.shields.io/badge/Paper-ACM_Multimedia_2026-blue.svg" alt="Paper"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://arxiv.org/abs/2609.39019"><img src="https://img.shields.io/badge/arXiv-2609.39019-b31b1b.svg" alt="arXiv: 2609.39019"></a>
</p>

This is the official PyTorch implementation of **"Synchronous Multi-view Neural Diffusion"**, published in the proceedings of *ACM Multimedia 2026 (MM '26)*.

---

## Requirements

The code has been tested with Python 3.9 and PyTorch 2.1.0.

```bash
pip install -r requirements.txt
```

## Data

Datasets can be downloaded from [MultiView-Learning-Benchmark](https://github.com/LosparkSayoji/MultiView-Learning-Benchmark).
After downloading, specify the dataset directory with `--data_path`.

## Usage

Multi-view classification and multi-omics:

```bash
cd multiview_omics
python main.py --dataset scene15 --data_path "/path/to/multiview-data" --device 0
```

Heterogeneous graph node classification:

```bash
cd heterogeneous_graph
python hetero_main.py --dataset freebase --data_path "/path/to/heterogeneous-data" --device 0
```

Add `--no-cuda` to run on CPU.

## Citation

```bibtex
@inproceedings{shi2026synmdiff,
  author    = {Shi, Yongquan and Huang, Weijun and Pi, Yueyang and Zhao, Wendi and Shi, Yiqing and Wang, Shiping},
  title     = {Synchronous Multi-view Neural Diffusion},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  pages     = {8896--8905},
}
```
