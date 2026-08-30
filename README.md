<p align="center">
  <a href="README.md">English</a> |
  <a href="README_KR.md">한국어</a>
</p>

# U-Net Skip Connection
### Oxford-IIIT Pet Binary Segmentation

This project implements binary semantic segmentation on the Oxford-IIIT Pet dataset and investigates whether **U-Net skip connections actually improve segmentation performance**.

The main question of this project is:

> **When spatial information is lost in the encoder, does passing high-resolution features directly to the decoder through skip connections actually improve segmentation performance?**

First, I compared a simple Encoder–Decoder with a bottleneck resolution of $32 \times 32$ against a U-Net with skip connections.

Contrary to the initial expectation, the performance difference between the two models was very small.

This led to an additional hypothesis:

> **Perhaps the bottleneck resolution is still too large, so the amount of spatial information lost by the encoder is not large enough for skip connections to provide a clear advantage.**

To test this hypothesis, I added another pooling stage and reduced the bottleneck resolution to $16 \times 16$. I then compared a Deep Baseline and a Deep U-Net under this stronger spatial compression.

---

## 1. Dataset

The segmentation trimaps from the Oxford-IIIT Pet dataset were used.

The original trimap consists of three labels:

```text
1 → Pet
2 → Background
3 → Border
```

For binary segmentation, the labels were converted as follows:

```text
Pet                 → 1
Background / Border → 0
```

All images and masks were resized to $128 \times 128$.

`Bilinear interpolation` was used for images, while `nearest-neighbor interpolation` was used for segmentation masks to prevent class labels from changing during resizing.

The final tensor shapes were:

```text
Image : [3, 128, 128]
Mask  : [1, 128, 128]
```

<p align="center">
  <img src="results/figures/dataset_trimap.png" width="850">
</p>

---

## 2. Baseline Encoder–Decoder

First, I implemented a simple Encoder–Decoder without skip connections.

```text
Input
[3, 128, 128]

↓ ConvBlock 3 → 32
[32, 128, 128]

↓ MaxPool
[32, 64, 64]

↓ ConvBlock 32 → 64
[64, 64, 64]

↓ MaxPool
[64, 32, 32]

↓ ConvBlock 64 → 128
[128, 32, 32]

        Bottleneck
      [128, 32, 32]

↓ ConvTranspose 128 → 64
[64, 64, 64]

↓ ConvBlock 64 → 64

↓ ConvTranspose 64 → 32
[32, 128, 128]

↓ ConvBlock 32 → 32

↓ 1×1 Convolution

Output
[1, 128, 128]
```

In the Baseline model, the decoder does not directly receive intermediate encoder features.

Therefore, it must reconstruct the segmentation mask using only the information contained in the bottleneck representation.

---

## 3. U-Net with Skip Connections

In the U-Net, intermediate encoder feature maps are directly connected to decoder features with the same spatial resolution.

For example, at the first decoder stage, the upsampled decoder feature has shape

```math
[B, 64, 64, 64]
```

and the corresponding encoder feature also has shape

```math
[B, 64, 64, 64]
```

Concatenating the two tensors along the channel dimension produces

```math
[B, 128, 64, 64]
```

In PyTorch, this was implemented as:

```python
d1 = torch.cat([d1, e2], dim=1)
```

The overall structure is:

```text
Encoder                               Decoder

e1 [32,128,128] ───────────────────────────┐
 ↓ Pool                                    │
                                          │
e2 [64,64,64] ─────────────────┐           │
 ↓ Pool                        │           │
                               │           │
Bottleneck [128,32,32]         │           │
 ↓                             │           │
Up [64,64,64] ←────────────────┘           │
 ↓                                         │
Up [32,128,128] ←──────────────────────────┘
 ↓
Output [1,128,128]
```

Through skip connections, the decoder can directly use high-resolution spatial features extracted by the encoder in addition to the bottleneck representation.

---

## 4. Training

The Baseline and U-Net were trained under nearly identical conditions.

| Setting | Value |
|---|---|
| Dataset | Oxford-IIIT Pet |
| Task | Binary Semantic Segmentation |
| Image Size | $128 \times 128$ |
| Batch Size | 16 |
| Loss | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | $10^{-3}$ |
| Training Epochs | approximately 20 |
| Threshold | 0.5 |

The final layer of each model outputs raw logits without applying sigmoid.

For each pixel logit $z$, the foreground probability was computed during inference as

```math
p = \sigma(z)
```

The binary segmentation mask was then generated using a threshold of $0.5$:

```math
\hat{y}
=
\begin{cases}
1 & p \ge 0.5 \\
0 & p < 0.5
\end{cases}
```

---

## 5. Evaluation Metrics

Segmentation performance was evaluated using Mean IoU and Mean Dice coefficient.

Let the prediction mask be $\hat{Y}$ and the ground truth be $Y$.

IoU was defined as

```math
\mathrm{IoU}
=
\frac{|\hat{Y} \cap Y|}
{|\hat{Y} \cup Y|}
```

Dice coefficient was calculated as

```math
\mathrm{Dice}
=
\frac{2|\hat{Y} \cap Y|}
{|\hat{Y}| + |Y|}
```

IoU and Dice were calculated for each test image and then averaged across the full test set.

---

## 6. Shallow Architecture Results

The first experiment compared the Baseline and U-Net with a bottleneck resolution of $32 \times 32$.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline Encoder–Decoder | **0.6863** | **0.8004** |
| U-Net | 0.6823 | 0.7971 |

Contrary to the initial expectation, adding skip connections did not result in higher segmentation performance.

The difference between the two models was very small, and the qualitative results also did not show that the U-Net consistently produced better segmentation masks.

<p align="center">
  <img src="results/figures/shallow_predictions.png" width="950">
</p>

Both models generally recovered the location and overall silhouette of the pet.

However, both also showed similar failure patterns, including false positives in background regions, missing thin structures such as legs and tails, and inaccurate object boundaries.

---

## 7. Additional Ablation: Stronger Spatial Compression

Based on the first result, I formed the following hypothesis:

> **Perhaps the original encoder is too shallow, so enough spatial information remains in the bottleneck for the Baseline to reconstruct the mask without relying on skip connections.**

The original architecture used two pooling stages:

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32  ← Bottleneck
```

For the additional experiment, one more pooling stage was added:

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
    ↓
16 × 16  ← Bottleneck
```

The channel progression of the Deep architecture was:

```text
Encoder

3 → 32 → 64 → 128 → 256
```

The decoder reduced the channel dimension in the reverse direction:

```text
Decoder

256 → 128 → 64 → 32 → 1
```

Deep Baseline and Deep U-Net used the same encoder/decoder depth and bottleneck resolution.

Only the Deep U-Net included the following three skip connections:

```text
32 × 32   encoder feature → decoder
64 × 64   encoder feature → decoder
128 × 128 encoder feature → decoder
```

Both deep models were trained for 10 epochs using the same optimizer, learning rate, and loss function.

---

## 8. Deep Architecture Results

The results on the full test set were:

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

Even after increasing spatial compression, the Deep U-Net did not outperform the Deep Baseline.

The complete experimental results are summarized below.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline | 0.6863 | 0.8004 |
| U-Net | 0.6823 | 0.7971 |
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

<p align="center">
  <img src="results/figures/result_summary.png" width="900">
</p>

In this run, both Deep architectures achieved higher scores than their corresponding shallow architectures.

However, the shallow and deep models were not trained under completely identical experimental conditions, including the number of training epochs.

Therefore, this result alone is not sufficient to conclude that increased depth itself caused the performance improvement.

---

## 9. Results Summary

The initial expectation was:

```text
Baseline
    ↓
Spatial Information Loss

U-Net + Skip Connection
    ↓
High-Resolution Feature Transfer

→ Better Segmentation
```

However, the actual experimental results were different.

```text
Shallow Baseline ≈ Shallow U-Net

        ↓

"Was spatial compression too weak?"

        ↓

Additional ablation with 16×16 bottleneck

        ↓

Deep Baseline ≈ Deep U-Net
```

In this experiment, adding skip connections did not produce a consistent improvement in segmentation performance.

---

## 10. Discussion

The results of this experiment do **not** imply that skip connections are ineffective for segmentation in general.

There are several limitations to this experiment.

First, the architectures used in this project are much smaller than the original U-Net.

Second, only `BCEWithLogitsLoss` was used as the segmentation loss. Overlap-oriented objectives such as Dice Loss were not included.

Third, each architecture was evaluated using only one random initialization and one training run.

Because the observed metric differences between the models were very small, the ranking could potentially change due to random initialization or stochastic optimization.

Fourth, the Deep architecture experiment was designed after inspecting the test results of the first shallow experiment.

Therefore, the test set was not used as a completely untouched final holdout in the strict experimental sense.

A more rigorous experiment would use a separate validation set for architecture and hyperparameter decisions, while reserving the test set for a single final evaluation.

The most appropriate conclusion from this project is therefore:

> **Under the dataset, architecture, loss function, and training conditions used in this project, I could not observe a clear additional segmentation performance improvement from skip connections.**

---

## 11. What I Learned

This project focused not only on implementing U-Net, but also on directly comparing the effect of one of its major architectural components.

Initially, I expected that adding skip connections would naturally improve segmentation performance.

However, the experimental result differed from that expectation, which led to a new hypothesis and an additional experiment.

```text
Initial Hypothesis
        ↓
Controlled Experiment
        ↓
Unexpected Result
        ↓
New Hypothesis
        ↓
Additional Ablation
        ↓
Result Interpretation
```

The additional experiment also failed to support the initial hypothesis.

This showed that the fact that an architectural component is generally known to be effective does not guarantee that the same improvement will clearly appear under a limited dataset, architecture, and training setup.

---

## 12. Future Work

Possible extensions for a more rigorous comparison include:

- Repeating experiments with multiple random seeds and reporting `mean ± standard deviation`
- Separating train / validation / test splits
- Using BCE + Dice Loss
- Increasing encoder depth toward the original U-Net architecture
- Applying data augmentation
- Adding boundary-specific evaluation metrics
- Training for longer with learning-rate scheduling

---

## Final Result

| Architecture | Skip Connection | Bottleneck | Mean IoU | Mean Dice |
|---|:---:|:---:|---:|---:|
| Baseline | ✗ | $32 \times 32$ | 0.6863 | 0.8004 |
| U-Net | ✓ | $32 \times 32$ | 0.6823 | 0.7971 |
| Deep Baseline | ✗ | $16 \times 16$ | **0.7007** | **0.8102** |
| Deep U-Net | ✓ | $16 \times 16$ | 0.6927 | 0.8033 |

> **In this experiment, I did not observe a clear performance improvement from skip connections alone.  
> Rather than forcing the experiment toward the expected outcome, I treated the unexpected result as part of the project and explored a possible explanation through an additional ablation.**
