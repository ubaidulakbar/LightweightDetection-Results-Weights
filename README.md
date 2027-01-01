# Stamp Detection and Re-Identification Datasets

This repository provides datasets, experimental code, and supporting resources for stamp detection in document images and the study of negative allocation in deep metric learning. The associated research investigates lightweight stamp detection and the influence of triplet sampling strategies on identity matching.

## Downloads

- [Yolo-Stamp-3Cs detection dataset on Roboflow](https://universe.roboflow.com/stamp-detection-hnojr/yolo-stamp)
- [Detection model weights and stamp Re-ID dataset on Google Drive](https://drive.google.com/drive/folders/1Vn9GZzvC53Qt6rvT-FciMLmwhGet_NrC?usp=sharing)

## Stamp Detection

Yolo-Stamp-3Cs v15 contains 1,549 document images and 3,171 stamp annotations. Each annotation provides a bounding box and an outer-shape label: circle, rectangle, or triangle.

| Split | Images | Stamp annotations |
|---|---:|---:|
| Training | 1,089 | 2,246 |
| Validation | 230 | 458 |
| Test | 230 | 467 |
| **Total** | **1,549** | **3,171** |

The dataset draws on StaVer, DDI-100, and other public Roboflow projects. The published Roboflow version applies no additional preprocessing or augmentation.

## Stamp Re-Identification

The stamp Re-ID dataset supports fine-grained identity matching and controlled investigations of triplet sampling in deep metric learning. It includes visually similar stamp designs that differ in individual characters, symbols, graphical elements, or structural details.

Each distinct design represents a separate identity, regardless of its visual similarity to other designs. Different impressions or augmented views of the same design belong to the same identity.

### Dataset Composition

Approximately 25% of the stamp designs were obtained from existing datasets, including DDI-100 and StaVer. The remaining designs were generated with AI assistance using existing stamp designs as visual references. The authors manually reviewed and validated the generated designs for visual plausibility, identity consistency, and suitability for the experiments.

| Split | Identities |
|---|---:|
| Training | 5,457 |
| Validation | 606 |
| Test | 627 |
| **Total** | **6,690** |

The development collection contains 6,063 stamp designs, each represented by one reference image. Training views are generated through augmentation during training.

The held-out test collection contains 627 identities distributed across 36 base-design groups.

| Shape | Test identities |
|---|---:|
| Circular | 234 |
| Rectangular | 184 |
| Triangular | 209 |
| **Total** | **627** |

Visually similar variants retain separate identity labels. For example, `1.png`, `1_1.png`, and `1_2.png` represent three distinct stamp identities.

The collection is intended for research on identity matching, visual similarity, and metric learning. It does not establish the authenticity or legal validity of organizational stamps.

## Negative Allocation in Deep Metric Learning

The associated study investigates whether the distribution of visually similar negatives across training identities influences learning when the overall negative exposure remains controlled.

The experiments maintain a fixed global proportion of visually similar negatives while varying their allocation across anchor identities. They also examine whether differences persist when cumulative exposure is matched across training.

### Experimental Datasets

We conduct experiments on the stamp Re-ID dataset and Stanford Online Products (SOP) to investigate the behaviour of negative allocation across two different visual domains.

| Dataset | Training identities | Validation identities | Test identities |
|---|---:|---:|---:|
| Stamp | 5,457 | 606 | 627 |
| Stanford Online Products | 10,186 | 1,132 | 11,316 |

The Stanford Online Products dataset contains 120,053 images belonging to 22,634 product identities. The original training partition is divided into training and validation identities, while the official test partition remains unchanged.

### Negative Allocation Policies

Each training identity receives eight distinct negative identities per epoch and appears as a negative eight times per epoch. Across the complete training population, 50% of the assigned negatives belong to the visual neighbourhood of their respective anchors.

Visual neighbourhoods are constructed using a fixed descriptor combining gradient histograms and RGB information. The nearest 5% of other training identities form the neighbourhood of each anchor.

Six allocation policies are evaluated.

| Policy | Visually similar negatives per anchor per epoch | Matched cumulative allocation |
|---|---|---|
| Balanced | 4 | Yes |
| Partial | 2 or 6 | No |
| Concentrated | 0 or 8 | No |
| Unrestricted | Random allocation under the global constraint | No |
| Matched Partial | 2 or 6 | Yes |
| Matched Concentrated | 0 or 8 | Yes |

When the number of training identities is odd, one identity receives four visually similar negatives to preserve the global allocation constraint.

The balanced and matched policies assign exactly 320 visually similar negatives to each anchor identity over 80 epochs. The implementation separately records assigned exposure and exposure applied during optimization.

### Training Configuration

| Parameter | Value |
|---|---|
| Backbone | ShuffleNetV2 x0.5 |
| Initialization | Random |
| Pretrained weights | None |
| Input resolution | 128 × 128 |
| Embedding dimension | 128 |
| Loss function | Triplet loss |
| Margin | 0.30 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Learning rate schedule | Cosine annealing |
| Batch size | 64 |
| Training epochs | 80 |
| Training seeds | 0, 1, 2 |
| Negative identities per anchor | 8 |
| Global visually similar negative proportion | 50% |
| Checkpoint selection | Fixed final epoch |

The complete experiment consists of 36 training runs covering six allocation policies, two datasets, and three independent training seeds.

## Evaluation Protocols

### Full-Gallery Retrieval

The primary retrieval evaluation measures the ability of a learned embedding to retrieve the correct identity from a reference gallery.

For Stamp, the evaluation uses 5,786 unique query images representing 591 identities against a gallery of 627 reference designs.

For SOP, all 60,502 test images participate in leave-one-out retrieval across 11,316 product identities.

The evaluation includes full-gallery retrieval and visually restricted gallery analyses.

### Original Stamp Triplet Evaluation

The original evaluation collection contains 6,066 fixed triplets. Each triplet consists of an anchor, a positive belonging to the same identity, and a negative belonging to a different identity.

An image-level audit identified 136 cases containing identical anchor and positive inputs. A separate sensitivity analysis evaluates the remaining 5,930 cases containing three distinct model inputs.

### Supplementary Fixed Stamp Evaluation

A supplementary evaluation protocol uses 13,386 directed triplets constructed from the 627 held-out stamp identities.

| Structural group | Triplets |
|---|---:|
| Same base-design group | 12,132 |
| Same shape, different base-design group | 1,254 |
| **Total** | **13,386** |

Each reference design receives a reproducible synthetic positive view. The same evaluation triplets are used across all allocation policies and training seeds.

The structural groups describe relationships between stamp designs. They do not independently establish the difficulty of individual triplets.

### Evaluation Metrics

The evaluation includes the following metrics where applicable.

- Recall@1, Recall@5, and Recall@10
- Mean Average Precision (mAP)
- Mean Average Precision at R (mAP@R)
- Identity-averaged retrieval performance
- Two-candidate ranking accuracy
- Pooled Average Precision
- Equal Error Rate (EER)

### Additional Analyses

The experimental code also supports investigations of:

- Visual neighbourhood composition
- Negative assignment and exposure consistency
- Active triplet proportions
- Easy, semi-hard, and hard triplet distributions
- Identity-level supervision coverage
- Supervision inequality using the Gini coefficient
- Cumulative negative allocation
- Training dynamics and convergence
- Duplicate-input sensitivity
- Subgroup performance
- Backbone-based neighbourhood sensitivity
- Computational cost and training time

Results are summarized across three training seeds using the arithmetic mean and sample standard deviation. Statistical analyses use 10,000 bootstrap resamples to estimate uncertainty conditional on the observed training seeds.

## Repository Structure

| File or directory | Purpose |
|---|---|
| `prepare_datasets.py` | Dataset preparation and inventory verification |
| `allocate_negatives.py` | Negative allocation policies and exposure constraints |
| `benchmark_backbones.py` | Backbone and batch-size benchmarking |
| `pilot_training.py` | Preliminary training and convergence assessment |
| `train_models.py` | Model training, checkpointing, and validation |
| `analyse_supervision.py` | Identity-level supervision and exposure analysis |
| `evaluate_retrieval.py` | Gallery retrieval and original triplet evaluation |
| `evaluate_triplets.py` | Fixed supplementary triplet evaluation |
| `audit_duplicates.py` | Duplicate-input and gallery sensitivity analysis |
| `bootstrap_intervals.py` | Bootstrap confidence intervals and paired comparisons |
| `subgroup_analysis.py` | Subgroup performance and interaction analysis |
| `training_dynamics.py` | Training dynamics and computational analysis |
| `compare_policies.py` | Allocation policy comparisons |
| `combine_results.py` | Multi-seed result aggregation |
| `audit_neighbourhoods.py` | Neighbourhood construction and assignment verification |
| `study_reference.py` | Reference configuration and measurement loading |
| `verify_reproducibility.py` | Split, schedule, and result verification |
| `run_experiment.py` | Complete experimental pipeline |
| `collect_experimental_data.py` | Experimental data collection and archival |
| `splits/` | Identity partitions, schedule fingerprints, and reference measurements |
| `requirements.txt` | Python package dependencies |

## Installation

The reference experiments were conducted locally using an NVIDIA GeForce RTX 4060 Laptop GPU.

### Software Environment

| Component | Version |
|---|---|
| Python | 3.11 recommended |
| PyTorch | 2.5.1+cu124 |
| Torchvision | 0.20.1+cu124 |
| NumPy | 2.0.2 |
| Pillow | 11.1.0 |
| CUDA build | 12.4 |

Create a virtual environment and install the required dependencies using Windows CMD.

```cmd
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

### Dataset Organization

Organize the datasets within the project directory as follows.

```text
Dataset/
├── train_stamp/
│   ├── 1.png
│   ├── 2.png
│   └── ...
├── test_stamp/
│   ├── gallery/
│   │   ├── 1.png
│   │   ├── 1_1.png
│   │   ├── 1_2.png
│   │   └── ...
│   └── triplets/
│       ├── 1--1_1/
│       │   ├── anchor.png
│       │   ├── positive.png
│       │   └── negative.png
│       └── ...
├── train_SOP/
│   └── category/
│       └── product_id/
│           └── image.jpg
└── test_SOP/
    └── category/
        └── product_id/
            └── image.jpg
```

The SOP dataset must be obtained separately from its original distribution.

To organize the original SOP archive, run:

```cmd
python prepare_datasets.py --sop-zip Stanford_Online_Products.zip
```

For previously organized datasets, verify the directory structure and identity counts using:

```cmd
python prepare_datasets.py
```

## Running the Experiments

### Verify Experimental Constraints

Verify the identity partitions, allocation schedules, and negative assignment constraints without training any models.

```cmd
python verify_reproducibility.py
```

### Verify Training and Evaluation Inputs

Check dataset fingerprints, neighbourhood construction, and evaluation inputs before training.

```cmd
python run_experiment.py --device cuda --check-only
```

### Run the Complete Experiment

Train all six allocation policies sequentially across both datasets and all three training seeds, followed by evaluation and statistical analysis.

```cmd
python run_experiment.py --device cuda
```

The pipeline supports checkpoint-based recovery. Repeat the same command after an interruption to resume compatible incomplete runs.

### Verify Neighbourhoods and Assignments

Reconstruct the training neighbourhoods, verify recorded assignment histories, and perform the supplementary untrained-backbone analysis.

```cmd
python audit_neighbourhoods.py --device cuda
```

To reconstruct negative assignments for every training epoch, run:

```cmd
python audit_neighbourhoods.py --device cuda --all-epochs
```

### Optional Preliminary Experiments

Benchmark candidate backbones and batch sizes.

```cmd
python benchmark_backbones.py --device cuda --epochs 80
```

Run preliminary training with early stopping.

```cmd
python pilot_training.py --device cuda
```

## Experimental Outputs

The complete experimental pipeline generates the following output structure.

```text
experiment/
├── preflight/
├── models/
│   ├── seed_0/
│   ├── seed_1/
│   └── seed_2/
├── supervision/
├── gallery/
├── fixed/
├── sensitivity/
├── bootstrap/
├── subgroups/
├── dynamics/
├── combined/
├── schedule.csv
├── exposure.csv
├── comparisons.csv
├── reproduction.json
└── results_summary.zip
```

The `combined/` directory contains aggregated measurements across training seeds. The `results_summary.zip` archive contains the principal evaluation tables, experimental protocols, and statistical summaries.

### Verify Experimental Results

Compare reproduced measurements against the archived reference results using:

```cmd
python verify_reproducibility.py --results experiment\results_summary.zip
```

The verification procedure checks 36 allocation schedules and 1,962 reference measurements. The default numerical tolerance is 0.001 percentage points.

Differences in hardware, software versions, and numerical precision may affect exact reproducibility.

### Collect Experimental Data

The data collection utility packages available experimental outputs into a single archive.

Preview the available files and estimated uncompressed size.

```cmd
python collect_experimental_data.py --preview
```

Generate the experimental data archive.

```cmd
python collect_experimental_data.py
```

The resulting `Experimental_Data.zip` may contain:

- Training and validation histories
- Model checkpoints
- Identity partitions and allocation records
- CSV and JSON result tables
- NumPy arrays (`.npz` and `.npy`)
- Embeddings and triplet scores
- Bootstrap distributions
- Subgroup analyses
- Training dynamics
- Generated evaluation figures
- Experimental configurations
- SHA-256 checksums and file manifests

The collection utility preserves the original experimental files and excludes raw dataset directories by default. Missing experimental outputs are recorded in the collection report.

Verify the integrity of an existing archive using:

```cmd
python collect_experimental_data.py --verify Experimental_Data.zip
```

## Reproducibility and Research Scope

The repository provides the implementation, experimental configurations, identity partitions, allocation schedules, evaluation procedures, and statistical analyses required to reproduce the reported experiments using the corresponding datasets.

The study investigates how the allocation of visually similar negatives influences supervision and retrieval performance under controlled exposure conditions.

The findings are specific to the evaluated datasets, architectures, sampling constraints, and training configurations. Generalization to other architectures, datasets, and metric learning objectives requires further investigation.

## Licensing and Responsible Use

The datasets and experimental resources are provided for research and educational purposes.

The stamp collections incorporate material from existing public datasets and AI-assisted generation. Users should review the licensing conditions of the original datasets before redistributing or commercially using derived material.

The Stanford Online Products dataset remains subject to its original licensing and distribution conditions.

The stamp images should not be used for impersonation, document forgery, unauthorized reproduction of official seals, or fraudulent activities.

## Contact

**Ubaid Ul Akbar** · [GitHub](https://github.com/ubaidulakbar) · [Portfolio](https://ubaidulakbar.github.io/portfolio/)

## Citation

If you use these datasets, implementations, or experimental resources, please cite the relevant research papers and acknowledge the original source datasets.

The following BibTeX entries will be updated upon publication.

### Stamp Detection

```bibtex
@article{akbar_stamp_detection,
  title   = {To be updated upon publication},
  author  = {To be updated},
  journal = {To be updated},
  year    = {To be updated},
  volume  = {To be updated},
  number  = {To be updated},
  pages   = {To be updated},
  doi     = {To be updated}
}
```

### Negative Allocation in Deep Metric Learning

```bibtex
@article{akbar_negative_allocation,
  title   = {To be updated upon publication},
  author  = {To be updated},
  journal = {To be updated},
  year    = {To be updated},
  volume  = {To be updated},
  number  = {To be updated},
  pages   = {To be updated},
  doi     = {To be updated}
}
```
