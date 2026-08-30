<p align="center">
  <b>English</b> |
  <a href="README_KR.md">한국어</a>
</p>

# U-Net Skip Connection
### Oxford-IIIT Pet Binary Segmentation

<p align="center">
  <b>PyTorch · Oxford-IIIT Pet · Semantic Segmentation · Encoder–Decoder · U-Net · Skip Connection · IoU · Dice · Architecture Ablation</b>
</p>

## Overview

This project implements binary semantic segmentation on the Oxford-IIIT Pet dataset and investigates **whether U-Net skip connections actually improve segmentation performance**.

The main question of the project is:

> **When spatial information is lost in the encoder, does passing high-resolution features directly to the decoder through skip connections actually improve segmentation performance?**

First, I compared an Encoder–Decoder and a U-Net with a bottleneck resolution of $32 \times 32$.

Contrary to the initial expectation, the performance difference between the two models was very small.

This led to an additional hypothesis:

> **Perhaps the bottleneck resolution is still too large, so the amount of spatial information lost by the encoder is not large enough for skip connections to provide a clear advantage.**

To test this hypothesis, I added another pooling stage and reduced the bottleneck resolution to $16 \times 16$. I then compared a Deep Baseline and a Deep U-Net under stronger spatial compression.

The experiment was conducted in two stages.

| Stage | Comparison | Bottleneck | Purpose |
|---|---|:---:|---|
| 1 | Baseline vs U-Net | $32 \times 32$ | Test the effect of skip connections in the basic architecture |
| 2 | Deep Baseline vs Deep U-Net | $16 \times 16$ | Check whether the same trend remains under stronger spatial compression |

For each experiment, I directly compared the predicted masks and measured both Mean IoU and Mean Dice.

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

`Bilinear interpolation` was used for images, while `nearest-neighbor interpolation` was used for segmentation masks so that class labels would not change during resizing.

The final tensor shapes were:

```text
Image : [3, 128, 128]
Mask  : [1, 128, 128]
```

The original image, trimap, and binary mask are compared below.

<p align="center">
  <img src="results/figures/dataset_trimap.png" width="850">
</p>

This preprocessing step converts the original trimap into a binary segmentation target and establishes a data pipeline that processes images and masks together.

---

## 2. Baseline Encoder–Decoder

First, I implemented a simple Encoder–Decoder without skip connections.

The overall architecture is:

```text
Input            3 × 128 × 128
  ↓
ConvBlock        32 × 128 × 128
  ↓ MaxPool
ConvBlock        64 × 64 × 64
  ↓ MaxPool
Bottleneck      128 × 32 × 32
  ↓ ConvTranspose2d
Decoder Block    64 × 64 × 64
  ↓ ConvTranspose2d
Decoder Block    32 × 128 × 128
  ↓ 1×1 Conv
Output Mask       1 × 128 × 128
```

The encoder reduces the spatial resolution as follows:

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
```

The decoder then uses `ConvTranspose2d` to upsample the representation back to $128 \times 128$.

In the Baseline model, the decoder does not directly receive intermediate encoder features.

Therefore, it must reconstruct the segmentation mask using only the information contained in the bottleneck representation.

---

## 3. U-Net with Skip Connections

Next, I added skip connections to the same basic encoder–decoder structure.

Intermediate encoder feature maps were stored and concatenated with decoder features at matching spatial resolutions.

At the first decoder stage, the upsampled feature has shape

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

The overall U-Net structure is:

```mermaid
flowchart TD
    A["Input<br/>3 × 128 × 128"]

    B["Encoder Block 1<br/>32 × 128 × 128"]
    C["MaxPool<br/>32 × 64 × 64"]

    D["Encoder Block 2<br/>64 × 64 × 64"]
    E["MaxPool<br/>64 × 32 × 32"]

    F["Bottleneck<br/>128 × 32 × 32"]

    G["Upsample 1<br/>64 × 64 × 64"]
    H["Concat<br/>64 + 64 = 128 channels"]
    I["Decoder Block 1<br/>64 × 64 × 64"]

    J["Upsample 2<br/>32 × 128 × 128"]
    K["Concat<br/>32 + 32 = 64 channels"]
    L["Decoder Block 2<br/>32 × 128 × 128"]

    M["1×1 Convolution<br/>32 → 1"]
    N["Output Mask<br/>1 × 128 × 128"]

    A --> B --> C --> D --> E --> F
    F --> G --> H --> I --> J --> K --> L --> M --> N

    D -. "Skip Connection" .-> H
    B -. "Skip Connection" .-> K
```

The solid lines indicate the standard forward path, while the dotted lines represent skip connections that directly pass encoder features to the decoder.

For the first skip connection:

```text
Decoder feature : 64 channels
Encoder feature : 64 channels
                      ↓
Concatenate     : 128 channels
```

For the second skip connection:

```text
Decoder feature : 32 channels
Encoder feature : 32 channels
                      ↓
Concatenate     : 64 channels
```

The key difference between the Baseline and U-Net can be summarized as follows.

| Model | Information used by the decoder |
|---|---|
| Baseline | Only features passed through the bottleneck |
| U-Net | Bottleneck features + high-resolution encoder features |

Through skip connections, the decoder can directly access high-resolution spatial features extracted by the encoder in addition to the bottleneck representation.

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

The final layer of the model outputs raw logits without applying sigmoid.

For each pixel logit $z$, the foreground probability was computed during inference as

```math
p = \sigma(z)
```

The binary segmentation mask was then generated using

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

Let the prediction mask be $\hat{Y}$ and the ground truth mask be $Y$.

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

The difference between the two models was very small, making it difficult to claim that one architecture was clearly better based only on the quantitative metrics.

Predictions were also compared on the same test images using `Original / Ground Truth / Baseline / U-Net`.

<p align="center">
  <img src="results/figures/shallow_predictions.png" width="950">
</p>

Both models generally recovered the approximate location and overall silhouette of the pet.

However, both models showed similar failure patterns:

- false positives in background regions
- missing thin structures such as legs and tails
- object boundaries that were coarser than the ground truth
- excessive foreground expansion in visually complex backgrounds

The qualitative results also did not show that U-Net consistently produced better segmentation masks than the Baseline.

---

## 7. Additional Ablation: Stronger Spatial Compression

Based on the first result, I formed the following hypothesis:

> **Perhaps the original encoder is too shallow, leaving enough spatial information in the bottleneck for the Baseline to reconstruct the mask without a strong benefit from skip connections.**

To test this hypothesis, I added one more pooling stage.

| Architecture | Pooling Stages | Bottleneck Resolution |
|---|:---:|:---:|
| Shallow | 2 | $32 \times 32$ |
| Deep | 3 | $16 \times 16$ |

The Deep architecture reduced the spatial resolution as follows:

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
    ↓
16 × 16
```

The channel progression was:

```text
Encoder

3 → 32 → 64 → 128 → 256
```

The decoder reduced the number of channels in the reverse direction:

```text
Decoder

256 → 128 → 64 → 32 → 1
```

### Deep Baseline

The Deep Baseline used the additional encoder/decoder stage without skip connections.

```text
Input 128 × 128
   ↓
Encoder 1 : 32 channels
   ↓ Pool
Encoder 2 : 64 channels
   ↓ Pool
Encoder 3 : 128 channels
   ↓ Pool
Bottleneck : 256 channels, 16 × 16
   ↓
Decoder : 128 → 64 → 32 channels
   ↓
Output : 1 × 128 × 128
```

### Deep U-Net

The Deep U-Net used the same encoder/decoder depth but added three skip connections.

| Decoder Resolution | Decoder Feature | Skip Feature | Concatenated Channels |
|:---:|---:|---:|---:|
| $32 \times 32$ | 128 | 128 | 256 |
| $64 \times 64$ | 64 | 64 | 128 |
| $128 \times 128$ | 32 | 32 | 64 |

The main difference from the Deep Baseline is therefore that the corresponding encoder feature is additionally passed to each decoder resolution.

The Deep Baseline and Deep U-Net used the same encoder/decoder depth and bottleneck resolution.

Both deep models were trained for 10 epochs using the same optimizer, learning rate, and loss function.

---

## 8. Deep Architecture Results

The results on the full test set were:

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

Even after increasing spatial compression, the Deep U-Net did not outperform the Deep Baseline.

The results of all four models are summarized below.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline | 0.6863 | 0.8004 |
| U-Net | 0.6823 | 0.7971 |
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

The complete metric comparison is shown in the bar chart below.

<p align="center">
  <img src="results/figures/result_summary.png" width="900">
</p>

In this run, both Deep architectures achieved higher scores than their corresponding shallow architectures.

However, the shallow and deep models were not trained under completely identical experimental conditions, including the number of training epochs.

Therefore, this result alone is not sufficient to conclude that increased depth itself caused the performance improvement.

---

## 9. Results Summary

The same overall pattern appeared in both stages of the experiment.

| Comparison | Baseline IoU | U-Net IoU | Observation |
|---|---:|---:|---|
| Shallow | **0.6863** | 0.6823 | Nearly identical performance |
| Deep | **0.7007** | 0.6927 | Nearly identical performance |

The first experiment did not show a clear benefit from skip connections.

This motivated a second experiment with stronger bottleneck compression, but a similar result was observed.

Therefore, within the scope of this project, **adding skip connections did not produce a consistent improvement in segmentation performance**.

---

## 10. Discussion

In both the shallow and deep architectures, adding skip connections did not produce a clear improvement in Mean IoU or Mean Dice.

However, the performance differences between the models were very small.

Since this project used compact architectures and only a single training run for each model, the results should not be generalized to U-Net as a whole.

The results only indicate that a clear skip-connection advantage was not observed under this specific experimental setup.

---

## 11. What I Learned

This project focused not only on implementing U-Net, but also on directly comparing the effect of one of its major architectural components.

Initially, I expected that adding skip connections would naturally improve segmentation performance.

However, the experimental result differed from that expectation, which led to a new hypothesis and an additional ablation.

```text
Initial Hypothesis → Controlled Comparison → Unexpected Result
                   → New Hypothesis → Additional Ablation → Interpretation
```

The main concepts and implementation details I explored were:

- the structure of Oxford-IIIT Pet trimaps
- converting segmentation masks into binary targets
- why different interpolation methods are used for images and masks
- tensor shape changes through an Encoder–Decoder
- upsampling with `ConvTranspose2d`
- the structure of U-Net skip connections
- concatenating feature maps along the channel dimension
- pixel-wise classification with `BCEWithLogitsLoss`
- generating binary masks using sigmoid and thresholding
- calculating IoU and Dice coefficient
- combining qualitative visualization with quantitative metrics
- performing an ablation while controlling an architectural component
- forming and testing a follow-up hypothesis after an unexpected result

The additional experiment also did not support the initial hypothesis.

This showed that an architectural component being generally effective does not guarantee that the same improvement will clearly appear under a limited dataset, architecture, and training setup.

---

## 12. Future Work

The implementation could be extended into a more rigorous comparison by adding:

- repeated training with multiple random seeds and reporting `mean ± standard deviation`
- a separate validation set for architecture selection
- an objective ablation comparing BCE and BCE + Dice Loss
- encoder depth and channel width closer to the original U-Net
- data augmentation
- boundary-specific evaluation metrics
- longer training with learning-rate scheduling

---

## Final Result

| Architecture | Skip Connection | Bottleneck | Mean IoU | Mean Dice |
|---|:---:|:---:|---:|---:|
| Baseline | ✗ | $32 \times 32$ | 0.6863 | 0.8004 |
| U-Net | ✓ | $32 \times 32$ | 0.6823 | 0.7971 |
| Deep Baseline | ✗ | $16 \times 16$ | **0.7007** | **0.8102** |
| Deep U-Net | ✓ | $16 \times 16$ | 0.6927 | 0.8033 |
