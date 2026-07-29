# SynMDiff

Official implementation of **Synchronous Multi-view Neural Diffusion
(SynMDiff)**, accepted by ACM Multimedia 2026.

The paper has not been published yet. More details, complete experimental
instructions, and citation information will be added after publication.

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

Citation information will be updated after the paper is officially published.

## License

This project is released under the MIT License.
