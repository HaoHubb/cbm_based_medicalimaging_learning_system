# CBM-Based Medical Imaging Learning System

Built upon **Label-Free Concept Bottleneck Models (LF-CBM)** (ICLR 2023)

---

## Overview

This project extends the original **Label-Free Concept Bottleneck Model (LF-CBM)** framework into the domain of:

- Medical image diagnosis
- Adaptive medical education
- Human-centered AI learning systems
- Cognitive load adaptation
- Zone of Proximal Development (ZPD)

The goal is to build an interpretable AI-assisted medical learning framework that dynamically adapts diagnostic learning tasks according to students’ conceptual understanding and diagnostic performance.

---

## Original LF-CBM

This repository is built upon:

> Oikarinen, T., Das, S., Nguyen, L. M., & Weng, T.-W.
> *Label-free Concept Bottleneck Models*.
> International Conference on Learning Representations (ICLR), 2023.

Original paper:
https://openreview.net/forum?id=FlCg47MNvBA

Original LF-CBM framework transforms neural networks into interpretable Concept Bottleneck Models without requiring labeled concept annotations.

---

## Motivation

Medical education is not one-size-fits-all.

Students encounter learning tasks with different:

- Cognitive difficulty
- Pathological complexity
- Familiarity
- Intrinsic cognitive load

This project investigates how Concept Bottleneck Models can help medical students:

1. Reach and maintain the zone of actual development
2. Progressively enter the zone of proximal development
3. Improve diagnostic accuracy
4. Learn medical image interpretation through interpretable concepts

---

## Proposed Framework

The system combines:

- Label-Free Concept Bottleneck Models (CBM)
- GPT-assisted concept generation
- Reinforcement learning
- Adaptive curriculum learning
- Cognitive load theory
- Medical image diagnosis

---

## Pipeline

### 1. Initial Concept Generation

Medical images are processed through:

- Image encoder
- GPT-assisted concept generation
- Text encoder
- Concept filtering

Example generated concepts:

- Hyperintense lesion
- Midline shift
- Ventricular compression
- Ischemic stroke
- Perilesional edema
- Cerebral anatomy

---

### 2. Concept Selection

Submodular concept selection is used to identify the most informative and representative concepts.

---

### 3. Adaptive Learning Task Delivery

The framework dynamically updates learning tasks according to:

- Student diagnostic accuracy
- Familiarity of concept sets
- Learning progression
- Cognitive difficulty

---

## Zone of Actual Development

Students receive learning tasks with similar conceptual familiarity:

```text
F = yp
```

The objective is to stabilize diagnostic performance.

---

## Zone of Proximal Development

Students receive tasks with reduced familiarity:

```text
F = yp − Δyp
```

This gradually increases difficulty and promotes conceptual development.

---

## Educational Theory Integration

### Intrinsic Cognitive Load

Intrinsic cognitive load depends on:

- Pathological complexity
- Detectability of abnormalities
- Anatomical complexity
- Medical concept difficulty

### Extrinsic Cognitive Load

Extrinsic factors include:

- Image quality
- Contextual clues
- Learning time
- Motivation
- Instructional design

---

## Reinforcement Learning Component

The framework incorporates reinforcement learning to:

- Update learning tasks
- Record concepts
- Minimize uncertainty
- Optimize student progression

---

## Research Questions

1. How can Concept Bottleneck Models help medical students reach and maintain the zone of actual development during medical image diagnosis learning?

2. How can Concept Bottleneck Models help students progressively enter and maintain the zone of proximal development?

---

## Repository Structure

```text
.
├── clip/
├── colors/
├── glm_saga/
├── experiments/
├── train_cbm.py
├── evaluate_cbm.ipynb
├── GPT_initial_concepts.ipynb
├── GPT_conceptset_processor.ipynb
├── ConceptNet_conceptset.ipynb
├── training_commands.txt
└── README.md
```

---

## Setup

### 1. Install Environment

- Python 3.9
- PyTorch 1.13

Install dependencies:

```bash
pip install -r requirements.txt
```

---

### 2. Download Models

```bash
bash download_models.sh
```

---

### 3. Download Datasets

```bash
bash download_cub.sh
bash download_rn18_places.sh
```

ImageNet paths should be configured manually in:

```python
DATASET_ROOTS["imagenet_train"]
DATASET_ROOTS["imagenet_val"]
```

inside:

```text
data_utils.py
```

---

## Running the Models

### Create Initial Concept Sets (Optional)

Generate concepts using GPT:

```text
GPT_initial_concepts.ipynb
```

Process and filter concept sets:

```text
GPT_conceptset_processor.ipynb
```

Alternatively use:

```text
ConceptNet_conceptset.ipynb
```

---

### Train LF-CBM

```bash
python train_cbm.py --concept_set data/concept_sets/cifar10_filtered.txt
```

---

### Evaluate Models

Use:

```text
evaluate_cbm.ipynb
```

This includes:

- Accuracy evaluation
- Concept visualization
- Decision explanation
- Weight analysis

---

## Medical Education Extension

This project further extends LF-CBM into:

- Brain tumor diagnosis learning
- Adaptive medical curriculum design
- Human-AI collaborative diagnosis
- Personalized medical learning systems

---

## Future Directions

Potential future applications include:

- Skin cancer diagnosis
- Clinical decision support systems
- Human-centered medical AI
- AI-assisted residency training
- Personalized adaptive medical education

---

## Important Notes

Large datasets and pretrained weights are excluded from GitHub using `.gitignore`.

Examples include:

- ImageNet
- Places365
- Pretrained `.pth` models
- Saved checkpoints

---

## Sources

CUB dataset:
https://www.vision.caltech.edu/datasets/cub_200_2011/

Sparse final layer training:
https://github.com/MadryLab/glm_saga

CLIP:
https://github.com/openai/CLIP

LF-CBM:
https://openreview.net/forum?id=FlCg47MNvBA

---

## Author

Hao Yu  
PhD Candidate — Medical Education  
Maastricht University

Research Interests:

- Medical AI
- Concept Bottleneck Models
- Adaptive Learning
- Cognitive Load Theory
- Explainable AI
- Medical Education

---

## Citation

### Original LF-CBM

```bibtex
@inproceedings{oikarinenlabel,
  title={Label-free Concept Bottleneck Models},
  author={Oikarinen, Tuomas and Das, Subhro and Nguyen, Lam M and Weng, Tsui-Wei},
  booktitle={International Conference on Learning Representations},
  year={2023}
}
```

### This Medical Extension

Citation information will be updated after publication.
