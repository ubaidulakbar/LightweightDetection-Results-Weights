# Stamp Detection and Re-Identification Datasets

This repository provides resources for detecting stamps in document images and matching stamp impressions by identity. The associated manuscript is under review.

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

The Re-ID dataset supports instance-level stamp matching. Training images are organized in identity-specific folders. Each training identity was manually assigned to a shape group for triplet sampling. The training experiments used 15 generated images per identity, giving 90,945 training images.

| Shape group | Training identities | Evaluation source images |
|---|---:|---:|
| Circular | 2,089 | 217 |
| Rectangular | 2,006 | 184 |
| Triangular | 1,968 | 226 |
| **Total** | **6,063** | **627** |

A training triplet contains an anchor, a different image of the same identity, and a negative from a different identity. Shape-guided sampling controls whether the negative comes from the same shape group or a different one.

The evaluation protocol uses 6,066 fixed triplets built from the 627 source images. Each triplet contains an anchor, an augmented copy of that anchor as the positive, and an image of a different identity as the negative.

The Re-ID collection uses AI-assisted generation to provide controlled visual variations for research. It is intended for studying identity matching rather than authenticating real organizational stamps.

## Citation and Licensing

If you use these resources, please cite this repository and the relevant source datasets. Citation details for the associated manuscript will be added when they become publicly available.

Review the licenses of the original datasets before redistributing or commercially using derived material.

## Contact

**Ubaid Ul Akbar** · [GitHub](https://github.com/ubaidulakbar) · [Portfolio](https://ubaidulakbar.github.io/portfolio/
