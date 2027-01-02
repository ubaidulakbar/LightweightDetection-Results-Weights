# Stamp Detection and Re-Identification

This repository provides datasets, trained detection models, experimental implementations, and research results for two related studies on document image analysis and deep metric learning.

The first study investigates lightweight object detection for localizing and classifying stamps in document images. The second investigates how the allocation of visually similar negatives across training identities influences supervision and retrieval performance in deep metric learning.

## Contents

- [Resources and Downloads](#resources-and-downloads)
- [Stamp Detection](#stamp-detection)
  - [Detection Dataset](#detection-dataset)
  - [Detection Model Weights](#detection-model-weights)
- [Stamp Re-Identification](#stamp-re-identification)
  - [Re-Identification Dataset](#re-identification-dataset)
  - [Dataset Construction](#dataset-construction)
  - [Evaluation Protocols](#evaluation-protocols)
- [Negative Allocation in Deep Metric Learning](#negative-allocation-in-deep-metric-learning)
  - [Experimental Datasets](#experimental-datasets)
  - [Negative Allocation Policies](#negative-allocation-policies)
  - [Training Configuration](#training-configuration)
- [Experimental Results and Supplementary Data](#experimental-results-and-supplementary-data)
- [Repository Structure](#repository-structure)
- [Installation and Reproduction](#installation-and-reproduction)
- [Licensing and Responsible Use](#licensing-and-responsible-use)
- [Contact](#contact)
- [Citation](#citation)

## Resources and Downloads

| Resource | Description | Download |
|---|---|---|
| Yolo-Stamp-3Cs | Stamp detection dataset and annotations | [Roboflow](https://universe.roboflow.com/stamp-detection-hnojr/yolo-stamp) |
| Detection model weights | Trained detection checkpoints | [Google Drive](https://drive.google.com/drive/folders/1Vn9GZzvC53Qt6rvT-FciMLmwhGet_NrC?usp=sharing) |
| Stamp Re-ID dataset | Original designs, test gallery, evaluation triplets and identity partitions | [Google Drive](https://drive.google.com/drive/folders/1Vn9GZzvC53Qt6rvT-FciMLmwhGet_NrC?usp=sharing) |
| Research results | Experimental configurations, training histories and aggregated results | [GitHub Releases](https://github.com/ubaidulakbar/LightweightDetection-Results-Weights/releases) |
| Supplementary data | Numerical arrays, evaluation scores and supervision measurements | [GitHub Releases](https://github.com/ubaidulakbar/LightweightDetection-Results-Weights/releases) |
| Experimental implementation | Training, evaluation and statistical analysis code | [GitHub Repository](https://github.com/ubaidulakbar/LightweightDetection-Results-Weights) |

---

# Stamp Detection

Stamp detection involves locating stamp impressions within document images and identifying their outer geometric shapes. The detection study investigates the trade-off between detection accuracy, model complexity, and computational efficiency.

The detection task considers three shape categories.

- Circle
- Rectangle
- Triangle

These categories describe the outer geometry of a stamp. Individual stamp identities are addressed separately in the re-identification study.

## Detection Dataset

### Yolo-Stamp-3Cs

[Download the detection dataset from Roboflow](https://universe.roboflow.com/stamp-detection-hnojr/yolo-stamp)

Yolo-Stamp-3Cs v15 contains 1,549 document images and 3,171 stamp annotations. Each annotation provides a bounding box and an outer-shape label corresponding to a circular, rectangular, or triangular stamp.

The dataset draws on StaVer, DDI-100, and other public Roboflow projects.

### Dataset Distribution

| Split | Images | Stamp annotations |
|---|---:|---:|
| Training | 1,089 | 2,246 |
| Validation | 230 | 458 |
| Test | 230 | 467 |
| **Total** | **1,549** | **3,171** |

### Test Set Distribution

| Shape | Stamp instances |
|---|---:|
| Circle | 273 |
| Rectangle | 94 |
| Triangle | 100 |
| **Total** | **467** |

The published Roboflow version applies no additional preprocessing or augmentation.

Researchers reproducing the detection experiments should use the specified dataset version and retain the original training, validation, and test partitions.

## Detection Model Weights

[Download detection model weights from Google Drive](https://drive.google.com/drive/folders/1Vn9GZzvC53Qt6rvT-FciMLmwhGet_NrC?usp=sharing)

| Archive | Contents |
|---|---|
| `DetectionWeights.rar` | Trained model checkpoints associated with the stamp detection experiments |

The archive provides trained detection weights for inference, independent evaluation, and further experimental comparisons.

Download and extract the archive before loading the checkpoints. Use the corresponding model architecture, class definitions, and evaluation configuration when reproducing the reported results.

The detection checkpoints are independent of the metric learning experiments described below.

---

# Stamp Re-Identification

Stamp re-identification involves determining whether a query stamp impression corresponds to a particular reference design.

This task requires distinguishing identities that may share the same outer shape, internal layout, graphical elements, and textual structure. Even a small change in a character, symbol, or graphical element can distinguish two separate stamp designs.

The dataset supports investigations of fine-grained visual similarity, identity discrimination, image retrieval, and triplet-based deep metric learning.

## Re-Identification Dataset

[Download the Stamp Re-ID dataset from Google Drive](https://drive.google.com/drive/folders/1Vn9GZzvC53Qt6rvT-FciMLmwhGet_NrC?usp=sharing)

| Archive | Contents |
|---|---|
| `Stamp_ReID_Dataset.zip` | Original stamp designs, identity partitions, test gallery, original evaluation triplets, fixed evaluation protocol, augmentation parameters and verification files |

The complete collection contains 6,690 stamp identities, comprising 6,063 development identities and 627 held-out test identities.

### Identity Distribution

| Partition | Identities | Purpose |
|---|---:|---|
| Training | 5,457 | Representation learning |
| Validation | 606 | Training monitoring and validation analysis |
| Test | 627 | Held-out retrieval and identity matching |
| **Total** | **6,690** | |

Each development identity is represented by one original reference image. Training views are generated dynamically through augmentation.

### Test Gallery Distribution

The test gallery contains 627 distinct stamp designs organized into 36 base-design groups.

| Shape | Base-design groups | Test identities |
|---|---:|---:|
| Circular | 12 | 234 |
| Rectangular | 12 | 184 |
| Triangular | 12 | 209 |
| **Total** | **36** | **627** |

### Identity Naming Convention

The filename stem identifies an individual stamp design within its partition.

| Filename | Interpretation |
|---|---|
| `1.png` | Reference design |
| `1_1.png` | A distinct design related to the same base design |
| `1_2.png` | Another distinct design related to the same base design |

Although these designs may be visually similar, each represents a separate identity.

For example, a query belonging to `1.png` should match the reference identity `1.png`. Retrieving `1_1.png` or `1_2.png` constitutes an incorrect identity match.

Development and test partitions use independent numbering systems. Identical filenames across these partitions do not imply shared identities.

## Dataset Construction

Up to 20% of the 6,690 stamp designs were obtained from existing collections, including DDI-100 and the Stamp Verification (StaVer) dataset. The remaining designs were generated with AI assistance using existing stamps as visual references. The authors manually reviewed the generated designs for visual plausibility, structural variation, identity consistency, and suitability for fine-grained matching. The reported source proportions are estimates.

Additional identities were not created by editing existing designs. Transformations applied during training and evaluation preserve the identity of the source design.

A stamp identity is defined by its lettering, linework, symbols, and their relative positions and orientations. Designs sharing the same outline, inscription, or general layout may represent different identities when their distinguishing details differ.

The 627 held-out designs were selected to represent layouts uncommon in the development collection. All identity partitions were established before generating augmented views. The development and test collections use independent numbering systems.

The predominantly AI-generated composition of the collection and the use of transformed reference images should be considered when interpreting retrieval performance and generalization to independently acquired stamp impressions.

### Dataset Archive Structure

```text
Stamp_ReID_Dataset.zip
├── Dataset/
│   ├── train_stamp/
│   └── test_stamp/
│       ├── gallery/
│       ├── triplets/
│       ├── triplets.csv
│       ├── original/
│       │   ├── cases.csv
│       │   ├── gallery.csv
│       │   ├── queries.csv
│       │   ├── identities.csv
│       │   ├── audit.json
│       │   ├── duplicate_audit.json
│       │   └── view_parameters.npz
│       └── fixed/
│           ├── positives/
│           ├── identities.csv
│           ├── test_triplets.csv
│           ├── eligible_pairs.csv
│           ├── augmentation_parameters.json
│           ├── test_protocol.json
│           └── neighbours.npz
├── splits/
│   └── stamp/
│       ├── training_ids.csv
│       └── validation_ids.csv
├── checksums.csv
└── README.txt
```

The archive preserves the original image files, experimental identity partitions, evaluation cases, and fixed positive views. SHA-256 checksums are provided for file integrity verification.

## Evaluation Protocols

The Stamp Re-ID collection supports full-gallery retrieval and two-candidate matching. All reported Stamp evaluations use RGB images and the same held-out collection of 627 reference designs.

### 1. Controlled RGB Full-Gallery Retrieval

The primary evaluation measures whether a learned representation can retrieve the correct stamp design from the complete reference gallery. Each held-out design contributes five independently transformed queries, ensuring equal representation of all test identities.

| Property | Value |
|---|---:|
| Reference gallery identities | 627 |
| Represented query identities | 627 |
| Queries per identity | 5 |
| Total queries | 3,135 |
| Eligible references per query | 627 |
| Relevant references per query | 1 |
| Random seed | 19871 |

Each query is ranked against all 627 reference designs using cosine similarity between normalized embeddings.

Three transformation strengths are evaluated.

| Condition | Transformation multiplier | Additional smoothing |
|---|---:|---|
| Mild | 0.5 | None |
| Standard | 1.0 | None |
| Severe | 1.5 | 3 × 3 mean filter |

The standard condition uses the same transformation ranges as Stamp training and serves as the primary evaluation. Mild and severe conditions measure sensitivity to transformation strength.

All three conditions use the same underlying random draws. For each transformation parameter, its deviation from the midpoint of the standard range is multiplied by the corresponding transformation multiplier.

### 2. Reconstructed RGB Full-Gallery Retrieval

The reconstructed evaluation preserves the identity relationships and query reuse structure of the original 6,066 directed comparisons while generating new RGB transformations from the corresponding gallery references.

| Property | Value |
|---|---:|
| Reference gallery identities | 627 |
| Original directed comparisons | 6,066 |
| Distinct reconstructed queries | 5,786 |
| Represented query identities | 591 |
| Distractor-only identities | 36 |
| Repeated query uses | 280 |
| Eligible references per query | 627 |
| Random seed | 19875 |

The original comparison list contains every unordered pair of distinct designs within each of the 36 design families exactly once. Within each pair, the anchor identifier precedes the negative identifier in lexicographic order. Consequently, the final identifier in each family appears only as a competing reference.

One new RGB view is generated for each distinct query position using the standard Stamp transformation ranges, white padding, and eight-bit RGB storage. Transformations producing an exact copy of a reference or an earlier query are redrawn.

Each represented identity contributes between one and 32 distinct queries. Results are reported using both query-level averaging and equal weighting across represented identities.

The controlled and reconstructed protocols share the same reference gallery. Their comparison examines sensitivity to query construction, transformation realization, and unequal identity representation.

### 3. Reconstructed RGB Two-Candidate Matching

The reconstructed comparison list also supports two-candidate matching using 6,066 directed comparisons.

Each comparison consists of:

- An original gallery reference serving as the anchor.
- A reconstructed RGB transformation of the same design serving as the positive.
- A different reference design from the same family serving as the negative.

A comparison is classified correctly when the cosine similarity between the anchor and positive exceeds the cosine similarity between the anchor and negative. Ties are counted as incorrect predictions.

This evaluation measures the ability to distinguish a matching view from one competing design. Full-gallery retrieval instead requires ranking the correct reference among all 627 designs.

### 4. Fixed Structural Triplet Evaluation

A separate fixed evaluation contains 13,386 directed triplets constructed from all 627 held-out identities. One fixed positive view is generated for each gallery design using random seed 19872.

| Comparison group | Negative selection criterion | Triplets |
|---|---|---:|
| Within-family | Different identity within the same design family | 12,132 |
| Cross-family | Different design family with the same outer shape | 1,254 |
| Total | | 13,386 |

The within-family evaluation includes both directions of every eligible pair. The cross-family evaluation selects pairs from different families sharing the same outline, favouring designs with fewer selected comparisons and resolving ties using seed 0.

The same positive views, negative assignments, and comparison lists are used across all allocation policies and training seeds.

### 5. Supplementary Cross-Outline Evaluation

An additional 1,254 comparisons examine the influence of outline similarity on two-candidate matching.

The negative endpoints of the fixed cross-family comparisons are rearranged using random seed 71354 to construct cross-outline comparisons. This preserves the anchor-positive views and the frequencies of both endpoints.

| Property | Value |
|---|---:|
| Cross-outline comparisons | 1,254 |
| Random seed | 71354 |

These supplementary comparisons are reported separately and are excluded from the fixed total of 13,386 triplets.

### Evaluation Metrics

The following metrics are used for the reported retrieval and matching experiments.

| Metric | Purpose |
|---|---|
| Recall@1 | At least one relevant reference at the first retrieval position |
| Recall@5 | At least one relevant reference within the first five positions |
| Recall@10 | At least one relevant reference within the first ten positions |
| mAP | Mean average precision across the complete eligible gallery |
| mAP@R | Mean average precision calculated through the first R positions, where R is the number of relevant references |
| Identity-averaged retrieval | Retrieval performance with equal weighting across represented query identities |
| Triplet accuracy | Correct ordering of a positive and a negative relative to an anchor |

Each Stamp query has exactly one relevant gallery reference. Consequently, average precision equals the reciprocal rank of the correct reference, and mAP@R equals Recall@1.

For Stanford Online Products, every test photograph serves as a query against the remaining 60,501 photographs. All other photographs of the same product are relevant.

Full-gallery retrieval and two-candidate matching have different candidate-set sizes and comparison structures. Their absolute scores should be interpreted within their respective evaluation protocols.

---

# Negative Allocation in Deep Metric Learning

The associated metric learning study investigates whether the distribution of visually similar negatives across anchor identities influences learning when the overall negative exposure remains controlled.

A global sampling ratio specifies how many visually similar negatives are selected across the training population. It does not determine how those negatives are distributed among individual anchor identities.

The experiments examine whether different distributions of the same global negative budget produce differences in effective supervision, training dynamics, and retrieval performance.

## Experimental Datasets

The study evaluates negative allocation on two visual domains to examine whether the observed behaviour extends beyond stamp identity matching.

| Dataset | Training identities | Validation identities | Test identities |
|---|---:|---:|---:|
| Stamp | 5,457 | 606 | 627 |
| Stanford Online Products | 10,186 | 1,132 | 11,316 |

### Stanford Online Products

Stanford Online Products (SOP) contains 120,053 images representing 22,634 product identities.

| Partition | Images | Product identities |
|---|---:|---:|
| Original training partition | 59,551 | 11,318 |
| Official test partition | 60,502 | 11,316 |
| **Total** | **120,053** | **22,634** |

The original training partition is divided into training and validation identities. The official test partition remains unchanged.

The SOP dataset must be obtained separately from its original distribution. It is not included in the Stamp Re-ID dataset archive.

## Negative Allocation Policies

### Visual Neighbourhood Construction

A fixed visual descriptor combining gradient histograms and RGB information is used to construct an identity-level neighbourhood for each training identity.

The nearest 5% of other identities form the visual neighbourhood of an anchor identity.

| Dataset | Training identities | Neighbours per identity |
|---|---:|---:|
| Stamp | 5,457 | 273 |
| SOP | 10,186 | 509 |

The neighbourhoods remain fixed throughout training to maintain a consistent definition of visual similarity across sampling policies.

### Controlled Negative Exposure

The following constraints are maintained across the six allocation policies.

- Each anchor identity receives eight distinct negative identities per epoch.
- Each training identity appears as a negative eight times per epoch.
- Exactly 50% of all assigned negatives belong to the visual neighbourhoods of their respective anchors.
- Anchor-positive pair inventories are matched across policies.
- Negative image inventories are matched across policies.
- Model initialization is matched across policies within each training seed.
- Training duration and optimization settings remain fixed.

### Allocation Strategies

| Policy | Visually similar negatives per anchor per epoch | Matched cumulative allocation |
|---|---|---|
| Balanced | 4 | Yes |
| Partial | 2 or 6 | No |
| Concentrated | 0 or 8 | No |
| Unrestricted | Random allocation under the global constraint | No |
| Matched Partial | 2 or 6 | Yes |
| Matched Concentrated | 0 or 8 | Yes |

For policies that divide identities into two allocation groups, an odd number of training identities requires one neutral assignment of four visually similar negatives per epoch.

The balanced and matched policies assign exactly 320 visually similar negatives to every anchor identity over 80 epochs.

The matched policies support comparisons between different within-epoch allocation patterns while controlling cumulative assigned exposure.

The implementation records both assigned exposure and exposure applied during optimization, accounting for skipped optimizer updates.

## Training Configuration

| Parameter | Value |
|---|---|
| Backbone | ShuffleNetV2 x0.5 |
| Initialization | Random |
| Pretrained weights | None |
| Input resolution | 128 × 128 |
| Embedding dimension | 128 |
| Loss function | Triplet loss |
| Triplet margin | 0.30 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Minimum learning rate | 0.000001 |
| Weight decay | 0.0001 |
| Learning rate schedule | Cosine annealing |
| Batch size | 64 |
| Training epochs | 80 |
| Training seeds | 0, 1, 2 |
| Negative identities per anchor | 8 |
| Global visually similar negative proportion | 50% |
| Checkpoint selection | Fixed final epoch |

The complete experimental design comprises 36 training runs across six allocation policies, two datasets, and three independent training seeds.

### Re-Identification Model Weights

All metric learning models are trained from random initialization using the same backbone and embedding architecture.

The training implementation generates a separate final checkpoint for each combination of dataset, allocation policy, and training seed.

```text
experiment/models/seed_<seed>/<dataset>/<policy>/last.pt
```

The published result archives exclude model checkpoints and large intermediate training files. The provided implementation and experimental configurations support regeneration of the checkpoints through training.

### Additional Analyses

The experimental implementation includes analyses of:

- Visual neighbourhood composition and overlap.
- Negative assignment and cumulative exposure.
- Active triplet proportions.
- Easy, semi-hard, and hard triplet distributions.
- Identity-level supervision coverage.
- Supervision inequality measured using the Gini coefficient.
- Training dynamics and convergence.
- Duplicate-input sensitivity.
- Structural and density-based subgroup performance.
- Neighbourhood sensitivity using an untrained ShuffleNetV2 backbone.
- Training time and computational overhead.

---

# Experimental Results and Supplementary Data

[Access the experimental archives through GitHub Releases](https://github.com/ubaidulakbar/LightweightDetection-Results-Weights/releases)

The experimental results are organized into two archives to support independent inspection, statistical verification, and reproduction of the reported analyses.

## Research Results

### `Research_Results.zip`

This archive contains the principal experimental records and summarized measurements.

| Contents | Description |
|---|---|
| Experimental configurations | Training settings, sampling policies and evaluation protocols |
| Identity partitions | Training and validation identity assignments |
| Allocation schedules | Assigned negative quotas and schedule fingerprints |
| Exposure records | Assigned and applied negative exposure |
| Training histories | Epoch-level losses, validation measurements and training times |
| Retrieval results | Full-gallery and restricted-gallery measurements |
| Triplet evaluation | Original and fixed triplet evaluation results |
| Supervision analysis | Activity, coverage and inequality measurements |
| Statistical analysis | Bootstrap estimates, confidence intervals and paired differences |
| Subgroup analysis | Performance across structural and visual-density groups |
| Aggregated results | Individual seed measurements, means and sample standard deviations |
| Reproducibility records | Verification results and file checksums |

Researchers interested in inspecting the reported experimental findings can begin with this archive.

## Supplementary Data

### `Supplementary_Data.zip`

This archive contains numerical data supporting more detailed analysis and independent verification.

| File | Description |
|---|---|
| `identity_epochs.npz` | Consolidated identity-level supervision measurements across training |
| `validation.npz` | Individual validation query measurements |
| `full.npz` | Full-gallery retrieval measurements |
| `similar.npz` | Visually restricted gallery measurements |
| `triplet_scores.npz` | Individual fixed-triplet similarity scores and outcomes |
| `two_candidate.npz` | Original two-candidate evaluation measurements |
| `two_candidate_distinct.npz` | Distinct-input evaluation measurements |
| `mild.npz` | Retrieval measurements under mild synthetic transformations |
| `moderate.npz` | Retrieval measurements under moderate synthetic transformations |
| `severe.npz` | Retrieval measurements under severe synthetic transformations |
| `*_paired.npz` | Paired measurements supporting sensitivity analyses |

Both archives retain the experimental records for all three training seeds.

Large intermediate files, individual per-epoch numerical logs, cached embeddings, model checkpoints, and bootstrap draws are excluded to reduce storage requirements.

### Statistical Reporting

Experimental results are summarized across three independent training seeds using the arithmetic mean and sample standard deviation.

Policies are paired by dataset and training seed. The principal comparisons examine:

- Partial minus Concentrated.
- Matched Partial minus Matched Concentrated.
- The change in the Partial–Concentrated difference after equalizing cumulative scheduled exposure.

All differences are calculated before rounding and reported in percentage points.

Full-gallery retrieval intervals are estimated using 10,000 paired bootstrap samples of query identities with replacement. Each sampled identity contributes all its associated queries. The same resampling weights are applied across allocation policies and training seeds.

The 2.5th and 97.5th percentiles provide pointwise 95% confidence intervals conditional on the fitted models and fixed galleries.

For reconstructed two-candidate matching, the bootstrap resamples anchor identities while retaining their associated comparisons. Additional sensitivity analyses account for shared anchor and negative identities.

For fixed structural matching, design families are resampled within each outline category while preserving the dependence between directed comparisons.

Bootstrap intervals describe uncertainty associated with the represented evaluation units. Variation across independent training runs is reported separately. Subgroup and sensitivity analyses are exploratory, and no adjustment for multiple comparisons is applied.

---

# Repository Structure

The experimental implementation is organized according to the purpose of each script.

## Dataset Preparation and Sampling

| File | Purpose |
|---|---|
| `prepare_datasets.py` | Dataset preparation and inventory verification |
| `allocate_negatives.py` | Negative allocation schedules and exposure constraints |
| `audit_neighbourhoods.py` | Visual neighbourhood construction and assignment verification |
| `study_reference.py` | Reference configurations and archived measurements |
| `splits/` | Identity partitions, schedule fingerprints and reference measurements |

## Training

| File | Purpose |
|---|---|
| `benchmark_backbones.py` | Backbone and batch-size benchmarking |
| `pilot_training.py` | Preliminary training and convergence assessment |
| `train_models.py` | Model training, validation and checkpoint management |
| `run_experiment.py` | Complete sequential training and evaluation pipeline |

## Evaluation and Analysis

| File | Purpose |
|---|---|
| `evaluate_retrieval.py` | Gallery retrieval and original triplet evaluation |
| `evaluate_triplets.py` | Fixed structural triplet evaluation |
| `analyse_supervision.py` | Identity-level supervision and exposure analysis |
| `audit_duplicates.py` | Duplicate-input and gallery sensitivity analysis |
| `bootstrap_intervals.py` | Bootstrap confidence intervals and paired comparisons |
| `subgroup_analysis.py` | Subgroup performance and interaction analysis |
| `training_dynamics.py` | Training dynamics and computational analysis |
| `compare_policies.py` | Allocation policy comparisons |
| `combine_results.py` | Multi-seed result aggregation |

## Reproducibility and Utilities

| File | Purpose |
|---|---|
| `verify_reproducibility.py` | Identity split, allocation schedule and result verification |
| `collect_experimental_data.py` | Experimental output collection and archival |
| `requirements.txt` | Python dependencies |

---

# Installation and Reproduction

The following instructions apply to the negative allocation experiments on Stamp and Stanford Online Products.

## 1. Software and Hardware Environment

The reference experiments were conducted locally using an NVIDIA GeForce RTX 4060 Laptop GPU.

| Component | Version |
|---|---|
| Python | 3.11 recommended |
| PyTorch | 2.5.1+cu124 |
| Torchvision | 0.20.1+cu124 |
| NumPy | 2.0.2 |
| Pillow | 11.1.0 |
| CUDA build | 12.4 |

A CUDA-enabled GPU is required for the complete training pipeline.

## 2. Clone the Repository

```cmd
git clone https://github.com/ubaidulakbar/LightweightDetection-Results-Weights.git
cd LightweightDetection-Results-Weights
```

Alternatively, download and extract the repository using the **Code → Download ZIP** option on GitHub.

Run the remaining commands from the directory containing `run_experiment.py` and `requirements.txt`.

## 3. Install Dependencies

Create and activate a Python virtual environment using Windows CMD.

```cmd
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Verify GPU availability.

```cmd
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## 4. Prepare the Datasets

Download and extract `Stamp_ReID_Dataset.zip` from the shared Google Drive folder.

Place the extracted `Dataset` directory alongside the experimental scripts. Retain the repository's original `splits/` directory.

Obtain the Stanford Online Products dataset separately and organize the original archive using:

```cmd
python prepare_datasets.py --sop-zip Stanford_Online_Products.zip
```

The expected dataset organization is shown below.

```text
Dataset/
├── train_stamp/
├── test_stamp/
│   ├── gallery/
│   ├── triplets/
│   ├── triplets.csv
│   ├── original/
│   └── fixed/
├── train_SOP/
│   └── category/
│       └── product_id/
│           └── image.jpg
└── test_SOP/
    └── category/
        └── product_id/
            └── image.jpg
```

Verify the prepared datasets.

```cmd
python prepare_datasets.py
```

Preserve the original image files, identity names, directory organization, and experimental partitions.

## 5. Verify Experimental Constraints

Verify the archived identity partitions, all 36 allocation schedules, and negative assignment constraints.

```cmd
python verify_reproducibility.py
```

This verification can be performed without training the models.

To inspect the allocation schedules independently, run:

```cmd
python run_experiment.py --schedule-only
```

## 6. Verify Training and Evaluation Inputs

Run the preflight checks before starting the complete experiment.

```cmd
python run_experiment.py --device cuda --check-only
```

The preflight procedure checks development images, identity partitions, neighbourhood fingerprints, evaluation inputs, and the fixed triplet manifest.

A verification failure indicates that the supplied inputs or computational environment differ from the expected experimental configuration.

## 7. Run the Complete Experiment

```cmd
python run_experiment.py --device cuda
```

The command sequentially performs training and evaluation across all six allocation policies, both datasets, and all three training seeds.

The pipeline includes:

1. Dataset and protocol verification.
2. Visual neighbourhood construction.
3. Negative allocation and exposure verification.
4. Model training and validation.
5. Identity-level supervision analysis.
6. Full-gallery retrieval evaluation.
7. Original and fixed triplet evaluation.
8. Duplicate-input sensitivity analysis.
9. Bootstrap estimation and paired comparisons.
10. Subgroup and training dynamics analyses.
11. Multi-seed aggregation and result verification.

The implementation supports checkpoint-based recovery. Repeat the same command after an interruption to resume compatible incomplete runs.

## 8. Verify Visual Neighbourhoods and Assignments

```cmd
python audit_neighbourhoods.py --device cuda
```

This command checks the training assignment histories and reconstructs the first-epoch assignments for all experimental configurations.

It also performs the supplementary neighbourhood analysis using the randomly initialized ShuffleNetV2 backbone.

To reconstruct every historical negative assignment, run:

```cmd
python audit_neighbourhoods.py --device cuda --all-epochs
```

## 9. Verify Reproduced Results

```cmd
python verify_reproducibility.py --results experiment\results_summary.zip
```

The verification procedure compares 1,962 reference measurements against the reproduced results.

The default numerical tolerance is 0.001 percentage points. Differences in hardware, numerical precision, and software versions may affect exact reproducibility.

The published research results can also be checked directly.

```cmd
python verify_reproducibility.py --results Research_Results.zip
```

## 10. Collect Experimental Outputs

Preview the available experimental files and their estimated uncompressed size.

```cmd
python collect_experimental_data.py --preview
```

Generate a complete experimental archive.

```cmd
python collect_experimental_data.py
```

Verify the generated archive.

```cmd
python collect_experimental_data.py --verify Experimental_Data.zip
```

The complete local archive includes large intermediate files and model checkpoints. Its size will exceed that of the two publication archives.

## Optional Preliminary Experiments

### Backbone Benchmarking

```cmd
python benchmark_backbones.py --device cuda --epochs 80
```

### Pilot Training

```cmd
python pilot_training.py --device cuda
```

These procedures support computational benchmarking and preliminary training analysis. They are independent of the fixed-duration main experiment.

## Expected Output Structure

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

The `combined/` directory contains aggregated measurements across training seeds. The `comparisons.csv` file contains policy contrasts, while `reproduction.json` summarizes numerical agreement with the archived reference measurements.

---

## Research Scope and Limitations

The detection and re-identification studies address different components of document image analysis. The detection experiments investigate stamp localization, outer-shape classification, and computational efficiency. The metric learning experiments investigate how negative allocation influences training supervision and identity retrieval under controlled experimental conditions.

The re-identification experiments use identity-level image inputs. Error propagation through an end-to-end detection and re-identification system has not been evaluated.

The following considerations are relevant when interpreting the findings:

- The Stamp collection consists predominantly of AI-generated designs.
- The held-out Stamp collection contains intentionally selected layouts uncommon in the development collection.
- Both RGB retrieval protocols evaluate transformed copies of gallery references and share the same underlying source designs.
- Independently acquired stamp impressions are required to assess generalization to variations in ink transfer, pressure, wear, and acquisition conditions.
- The experiments use one compact backbone, one triplet loss, a fixed visual neighbourhood representation, and a 50% global neighbour allocation.
- Cumulative exposure is equalized at the scheduling level. Mixed-precision training can introduce small differences in exposure retained after skipped optimizer updates.
- The comparison covers three independent training seeds per policy and dataset.
- Bootstrap confidence intervals are conditional on the fitted models and evaluation collections.
- Retrieval performance is evaluated under a closed-gallery setting in which every query has a relevant reference.
- Stamp identity matching alone cannot establish document authenticity, institutional authorization, or the physical origin of an impression.
- 
---

# Licensing and Responsible Use

The resources in this repository are intended to support research, education, reproducibility, and independent experimental verification.

The stamp datasets incorporate material from existing public datasets and AI-assisted generation. Researchers should acknowledge the original data sources and review their respective licenses and redistribution conditions before using or distributing derived material.

Stanford Online Products remains subject to its original licensing and distribution conditions.

The stamp images should not be used for document forgery, impersonation, unauthorized reproduction of official seals, or fraudulent activities.

---

# Contact

**Ubaid Ul Akbar**

- [GitHub](https://github.com/ubaidulakbar)
- [Portfolio](https://ubaidulakbar.github.io/portfolio/)

For questions concerning dataset access, experimental configurations, reproducibility, or research collaboration, please contact the author or open an issue in this repository.

---

# Citation

If you use the datasets, trained models, experimental implementation, or supplementary results in your research, please cite the corresponding publication and acknowledge the original source datasets.

The following citation entries will be updated upon publication.

## Stamp Detection

```bibtex
@article{Ubaid_detection,
  title     = {To be updated upon publication},
}
```

## Negative Allocation in Deep Metric Learning

```bibtex
@article{Ubaid_Re-ID,
  title     = {To be updated upon publication},
}
```
