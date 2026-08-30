<p align="center">
  <a href="README.md">English</a> |
  <b>한국어</b>
</p>

# U-Net Skip Connection
### Oxford-IIIT Pet Binary Segmentation

<p align="center">
  <b>PyTorch · Oxford-IIIT Pet · Semantic Segmentation · Encoder–Decoder · U-Net · Skip Connection · IoU · Dice · Architecture Ablation</b>
</p>

## Overview

이 프로젝트에서는 Oxford-IIIT Pet dataset을 이용하여 binary semantic segmentation을 구현하고, **U-Net의 skip connection이 segmentation 성능을 실제로 개선하는지** 비교했다.

이 프로젝트에서 확인하고자 한 질문은 다음과 같다.

> **Encoder에서 spatial information이 손실될 때, high-resolution feature를 skip connection으로 decoder에 전달하면 segmentation 성능이 실제로 향상되는가?**

먼저 bottleneck resolution이 $32 \times 32$인 Encoder–Decoder와 U-Net을 비교했다.

예상과 달리 두 model의 성능 차이는 거의 나타나지 않았다.

이에

> **Bottleneck의 spatial resolution이 너무 높아 skip connection이 보완해야 할 spatial information loss가 충분히 크지 않은 것이 아닐까?**

라는 추가 가설을 세웠고, pooling stage를 하나 더 추가하여 bottleneck을 $16 \times 16$까지 압축한 Deep Baseline과 Deep U-Net을 다시 비교했다.

전체 실험 흐름은 다음과 같다.

```mermaid
flowchart TD
    A["Oxford-IIIT Pet<br/>Binary Segmentation"]
    B["Baseline Encoder–Decoder<br/>Bottleneck 32 × 32"]
    C["U-Net<br/>Skip Connections"]
    D["Qualitative Comparison<br/>Prediction Masks"]
    E["IoU / Dice Evaluation"]
    F["Similar Performance"]
    G["New Hypothesis<br/>Spatial compression이 약한가?"]
    H["Deep Baseline<br/>Bottleneck 16 × 16"]
    I["Deep U-Net<br/>Bottleneck 16 × 16"]
    J["Final Comparison"]

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    G --> I
    H --> J
    I --> J
```

---

## 1. Dataset

Oxford-IIIT Pet dataset의 segmentation trimap을 사용했다.

원본 trimap은 다음 세 label로 구성되어 있다.

```text
1 → Pet
2 → Background
3 → Border
```

본 프로젝트에서는 binary segmentation을 수행하기 위해 다음과 같이 변환했다.

```text
Pet                 → 1
Background / Border → 0
```

모든 image와 mask는 $128 \times 128$로 resize했다.

Image에는 `bilinear interpolation`을 사용했고, segmentation mask에는 class label이 interpolation 과정에서 변하지 않도록 `nearest-neighbor interpolation`을 사용했다.

최종 tensor shape은 다음과 같다.

```text
Image : [3, 128, 128]
Mask  : [1, 128, 128]
```

실제 image, original trimap, binary mask를 비교하면 다음과 같다.

<p align="center">
  <img src="results/figures/dataset_trimap.png" width="850">
</p>

이를 통해 original trimap을 binary segmentation target으로 변환하고, image와 mask를 함께 처리하는 data pipeline을 구성했다.

---

## 2. Baseline Encoder–Decoder

먼저 skip connection이 없는 간단한 Encoder–Decoder를 구현했다.

```mermaid
flowchart TD
    A["Input<br/>3 × 128 × 128"]

    B["ConvBlock<br/>3 → 32<br/>32 × 128 × 128"]
    C["MaxPool<br/>32 × 64 × 64"]

    D["ConvBlock<br/>32 → 64<br/>64 × 64 × 64"]
    E["MaxPool<br/>64 × 32 × 32"]

    F["Bottleneck<br/>ConvBlock 64 → 128<br/>128 × 32 × 32"]

    G["ConvTranspose2d<br/>128 → 64<br/>64 × 64 × 64"]
    H["ConvBlock<br/>64 → 64"]

    I["ConvTranspose2d<br/>64 → 32<br/>32 × 128 × 128"]
    J["ConvBlock<br/>32 → 32"]

    K["1×1 Convolution<br/>32 → 1"]
    L["Output Mask<br/>1 × 128 × 128"]

    A --> B --> C --> D --> E --> F
    F --> G --> H --> I --> J --> K --> L
```

Encoder에서는 pooling을 통해 spatial resolution을

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
```

로 감소시켰다.

Decoder에서는 `ConvTranspose2d`를 이용해 다시 $128 \times 128$ resolution까지 upsampling했다.

Baseline에서는 decoder가 encoder의 intermediate feature를 직접 전달받지 않는다.

따라서 segmentation mask를 복원하기 위해 bottleneck representation에 포함된 정보만을 사용한다.

---

## 3. U-Net with Skip Connections

다음으로 Baseline과 동일한 기본 encoder–decoder 구조에 skip connection을 추가했다.

Encoder의 intermediate feature map을 저장한 뒤 동일한 spatial resolution을 가지는 decoder feature와 concatenate했다.

첫 번째 decoder stage에서 upsampling된 feature의 shape은

```math
[B, 64, 64, 64]
```

이고 encoder feature 역시

```math
[B, 64, 64, 64]
```

이다.

두 tensor를 channel dimension으로 concatenate하면

```math
[B, 128, 64, 64]
```

가 된다.

PyTorch에서는 다음과 같이 구현했다.

```python
d1 = torch.cat([d1, e2], dim=1)
```

U-Net의 전체 구조는 다음과 같다.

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

실선은 일반적인 forward path를 나타내고, 점선은 encoder feature를 decoder로 직접 전달하는 skip connection을 나타낸다.

첫 번째 skip connection에서는

```text
Decoder feature : 64 channels
Encoder feature : 64 channels
                      ↓
Concatenate     : 128 channels
```

이 되고, 두 번째 skip connection에서는

```text
Decoder feature : 32 channels
Encoder feature : 32 channels
                      ↓
Concatenate     : 64 channels
```

이 된다.

Baseline과 U-Net의 핵심적인 차이는 다음과 같이 정리할 수 있다.

```mermaid
flowchart LR
    subgraph A["Baseline"]
        A1["Encoder"]
        A2["Bottleneck"]
        A3["Decoder"]

        A1 --> A2 --> A3
    end

    subgraph B["U-Net"]
        B1["Encoder"]
        B2["Bottleneck"]
        B3["Decoder"]

        B1 --> B2 --> B3
        B1 -. "High-resolution Features" .-> B3
    end
```

Skip connection을 통해 decoder는 bottleneck representation뿐 아니라 encoder에서 추출한 high-resolution spatial feature를 직접 사용할 수 있다.

---

## 4. Training

Baseline과 U-Net은 가능한 한 동일한 조건에서 학습했다.

| Setting | Value |
|---|---|
| Dataset | Oxford-IIIT Pet |
| Task | Binary Semantic Segmentation |
| Image Size | $128 \times 128$ |
| Batch Size | 16 |
| Loss | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | $10^{-3}$ |
| Training Epochs | 약 20 |
| Threshold | 0.5 |

Model의 마지막 layer에서는 sigmoid를 적용하지 않고 raw logit을 출력했다.

각 pixel의 logit을 $z$라고 하면 inference 단계에서

```math
p = \sigma(z)
```

를 계산한 뒤,

```math
\hat{y}
=
\begin{cases}
1 & p \ge 0.5 \\
0 & p < 0.5
\end{cases}
```

를 이용하여 binary segmentation mask를 생성했다.

---

## 5. Evaluation Metrics

Segmentation 성능은 Mean IoU와 Mean Dice coefficient를 사용하여 평가했다.

Prediction mask를 $\hat{Y}$, ground truth를 $Y$라고 하면 IoU는

```math
\mathrm{IoU}
=
\frac{|\hat{Y} \cap Y|}
{|\hat{Y} \cup Y|}
```

로 정의했다.

Dice coefficient는

```math
\mathrm{Dice}
=
\frac{2|\hat{Y} \cap Y|}
{|\hat{Y}| + |Y|}
```

로 계산했다.

각 test image마다 IoU와 Dice를 계산한 뒤 전체 test set에 대해 평균을 구했다.

---

## 6. Shallow Architecture Results

첫 번째 실험에서는 bottleneck resolution이 $32 \times 32$인 Baseline과 U-Net을 비교했다.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline Encoder–Decoder | **0.6863** | **0.8004** |
| U-Net | 0.6823 | 0.7971 |

예상과 달리 skip connection을 추가한 U-Net이 Baseline보다 높은 segmentation performance를 기록하지 않았다.

두 model의 차이는 매우 작았으며 quantitative metric만으로 architecture의 우열을 판단하기 어려웠다.

같은 test image에 대해 `Original / Ground Truth / Baseline / U-Net` prediction을 비교했다.

<p align="center">
  <img src="results/figures/shallow_predictions.png" width="950">
</p>

Prediction을 살펴보면 두 model 모두 pet의 전체적인 위치와 silhouette는 비교적 잘 복원했다.

그러나 두 model 모두 다음과 같은 오류를 보였다.

- background의 일부를 pet으로 판단하는 false positive
- 다리나 꼬리와 같은 얇은 구조의 손실
- 실제 object보다 거친 boundary
- 복잡한 background에서 foreground가 과도하게 확장되는 현상

Qualitative result에서도 U-Net이 Baseline보다 일관되게 더 좋은 segmentation mask를 생성한다고 판단하기 어려웠다.

---

## 7. Additional Ablation: Stronger Spatial Compression

첫 번째 결과를 바탕으로 다음 가설을 세웠다.

> **기존 Encoder가 너무 얕기 때문에 bottleneck에서도 spatial information이 충분히 남아 있으며, 이 때문에 skip connection의 장점이 작게 나타난 것이 아닐까?**

이를 확인하기 위해 pooling stage를 하나 추가했다.

```mermaid
flowchart LR
    subgraph A["Shallow Architecture"]
        A1["Input<br/>128 × 128"]
        A2["64 × 64"]
        A3["Bottleneck<br/>32 × 32"]

        A1 --> A2 --> A3
    end

    subgraph B["Deep Architecture"]
        B1["Input<br/>128 × 128"]
        B2["64 × 64"]
        B3["32 × 32"]
        B4["Bottleneck<br/>16 × 16"]

        B1 --> B2 --> B3 --> B4
    end
```

Deep architecture에서는 spatial resolution을

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
    ↓
16 × 16
```

까지 감소시켰다.

Channel progression은 다음과 같이 설정했다.

```text
Encoder

3 → 32 → 64 → 128 → 256
```

Decoder에서는 반대로 channel을 감소시켰다.

```text
Decoder

256 → 128 → 64 → 32 → 1
```

### Deep Baseline

Deep Baseline은 추가된 encoder/decoder stage를 사용하지만 skip connection은 사용하지 않는다.

```mermaid
flowchart TD
    A["Input<br/>3 × 128 × 128"]

    B["Encoder 1<br/>32 × 128 × 128"]
    C["MaxPool"]

    D["Encoder 2<br/>64 × 64 × 64"]
    E["MaxPool"]

    F["Encoder 3<br/>128 × 32 × 32"]
    G["MaxPool"]

    H["Bottleneck<br/>256 × 16 × 16"]

    I["Decoder 1<br/>128 × 32 × 32"]
    J["Decoder 2<br/>64 × 64 × 64"]
    K["Decoder 3<br/>32 × 128 × 128"]

    L["Output<br/>1 × 128 × 128"]

    A --> B --> C --> D --> E --> F --> G --> H
    H --> I --> J --> K --> L
```

### Deep U-Net

Deep U-Net은 동일한 encoder/decoder depth를 사용하면서 세 개의 skip connection을 추가했다.

```mermaid
flowchart TD
    A["Input<br/>3 × 128 × 128"]

    B["e1<br/>32 × 128 × 128"]
    C["MaxPool"]

    D["e2<br/>64 × 64 × 64"]
    E["MaxPool"]

    F["e3<br/>128 × 32 × 32"]
    G["MaxPool"]

    H["Bottleneck<br/>256 × 16 × 16"]

    I["Upsample<br/>128 × 32 × 32"]
    J["Concat e3<br/>256 channels"]
    K["Decoder<br/>128 × 32 × 32"]

    L["Upsample<br/>64 × 64 × 64"]
    M["Concat e2<br/>128 channels"]
    N["Decoder<br/>64 × 64 × 64"]

    O["Upsample<br/>32 × 128 × 128"]
    P["Concat e1<br/>64 channels"]
    Q["Decoder<br/>32 × 128 × 128"]

    R["Output<br/>1 × 128 × 128"]

    A --> B --> C --> D --> E --> F --> G --> H
    H --> I --> J --> K --> L --> M --> N --> O --> P --> Q --> R

    F -. "Skip Connection" .-> J
    D -. "Skip Connection" .-> M
    B -. "Skip Connection" .-> P
```

Deep Baseline과 Deep U-Net은 동일한 encoder/decoder depth와 bottleneck resolution을 사용했다.

두 deep model은 동일한 optimizer, learning rate, loss function을 사용하여 각각 10 epochs 동안 학습했다.

---

## 8. Deep Architecture Results

전체 test set에 대한 결과는 다음과 같았다.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

Spatial compression을 더 강하게 만든 뒤에도 skip connection을 사용한 Deep U-Net이 Deep Baseline보다 높은 성능을 보이지 않았다.

전체 네 model의 결과를 정리하면 다음과 같다.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline | 0.6863 | 0.8004 |
| U-Net | 0.6823 | 0.7971 |
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

전체 metric을 bar chart로 비교하면 다음과 같다.

<p align="center">
  <img src="results/figures/result_summary.png" width="900">
</p>

이번 실행에서는 Deep architecture가 각각의 shallow architecture보다 높은 score를 기록했다.

다만 shallow model과 deep model은 training epoch을 포함해 모든 실험 조건이 완전히 동일하지 않았으므로, 이 결과만으로 **depth 증가 자체가 성능 향상의 원인이라고 단정하지는 않았다.**

---

## 9. Results Summary

전체 실험 과정은 다음과 같이 정리할 수 있다.

```mermaid
flowchart TD
    A["Initial Hypothesis<br/>Skip connection improves segmentation"]

    B["Shallow Baseline"]
    C["Shallow U-Net"]

    D["Similar IoU / Dice<br/>No clear advantage"]

    E["New Hypothesis<br/>Spatial compression이 약한가?"]

    F["Deep Baseline<br/>16 × 16 bottleneck"]
    G["Deep U-Net<br/>16 × 16 bottleneck"]

    H["Again similar IoU / Dice"]

    I["No clear skip-connection improvement<br/>under this setup"]

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E --> F
    E --> G
    F --> H
    G --> H
    H --> I
```

즉 본 실험에서는 skip connection을 추가했을 때 일관된 segmentation performance improvement가 나타나지 않았다.

---

## 10. Discussion

이번 실험 결과만으로 **skip connection이 segmentation에서 효과가 없다**고 결론 내릴 수는 없다.

본 실험에는 몇 가지 제한이 존재한다.

첫째, 사용한 architecture는 실제 original U-Net보다 훨씬 작은 compact network이다.

둘째, segmentation loss로 `BCEWithLogitsLoss`만 사용했으며 Dice Loss와 같은 overlap-oriented objective는 사용하지 않았다.

셋째, 각 architecture를 하나의 random initialization과 한 번의 training run으로만 평가했다.

실험에서 관찰된 model 간 metric 차이는 모두 매우 작기 때문에 random initialization이나 stochastic optimization에 의해 순서가 바뀔 가능성이 있다.

넷째, Deep architecture 실험은 첫 번째 shallow experiment의 test result를 확인한 이후 설계한 exploratory ablation이다.

따라서 이 프로젝트의 test set은 엄밀한 의미에서 완전히 untouched final holdout으로 사용되지 않았다.

보다 엄밀한 실험을 수행하려면 별도의 validation set을 구성하고 architecture 및 hyperparameter 결정은 validation set만을 사용한 뒤 test set은 마지막 한 번의 최종 평가에만 사용해야 한다.

따라서 이번 프로젝트에서 내릴 수 있는 가장 적절한 결론은 다음과 같다.

> **본 프로젝트에서 사용한 dataset, architecture, loss function 및 training condition에서는 skip connection으로 인한 추가적인 segmentation performance improvement를 명확하게 확인하지 못했다.**

---

## 11. What I Learned

이번 프로젝트에서는 U-Net을 단순히 구현하는 것보다 architecture의 구성 요소를 직접 비교하는 데 초점을 두었다.

처음에는 skip connection을 추가하면 당연히 segmentation 성능이 좋아질 것으로 예상했다.

하지만 실제 결과가 예상과 달랐고, 그 결과를 바탕으로 새로운 가설을 세웠다.

```mermaid
flowchart LR
    A["Initial Hypothesis"]
    B["Controlled Experiment"]
    C["Unexpected Result"]
    D["New Hypothesis"]
    E["Additional Ablation"]
    F["Result Interpretation"]

    A --> B --> C --> D --> E --> F
```

직접 확인한 내용은 다음과 같다.

- Oxford-IIIT Pet trimap의 구조
- segmentation mask를 binary target으로 변환하는 방법
- image와 mask에 서로 다른 interpolation을 사용하는 이유
- Encoder–Decoder의 tensor shape 변화
- `ConvTranspose2d`를 이용한 upsampling
- U-Net skip connection의 구조
- channel dimension을 기준으로 feature를 concatenate하는 방법
- `BCEWithLogitsLoss`를 이용한 pixel-wise classification
- sigmoid와 threshold를 이용한 binary mask 생성
- IoU와 Dice coefficient 계산
- qualitative result와 quantitative metric을 함께 비교하는 방법
- architecture component를 통제하여 비교하는 ablation
- 예상과 다른 결과를 바탕으로 새로운 가설을 만들고 다시 실험하는 과정

추가 실험에서도 처음 가설을 지지하는 결과가 나타나지는 않았다.

이를 통해 특정 architecture가 일반적으로 효과적이라는 사실과, 제한된 dataset 및 training setup에서 동일한 효과를 재현하는 것은 별개의 문제라는 점을 확인했다.

---

## 12. Future Work

보다 엄밀한 실험을 위해 다음과 같은 확장이 가능하다.

- 여러 random seed에서 반복 학습 후 `mean ± standard deviation` 비교
- Train / validation / test split 분리
- BCE + Dice Loss 적용
- Original U-Net에 가까운 encoder depth 사용
- Data augmentation 적용
- Boundary-specific metric 추가
- 더 긴 training과 learning-rate scheduling 적용

---

## Final Result

| Architecture | Skip Connection | Bottleneck | Mean IoU | Mean Dice |
|---|:---:|:---:|---:|---:|
| Baseline | ✗ | $32 \times 32$ | 0.6863 | 0.8004 |
| U-Net | ✓ | $32 \times 32$ | 0.6823 | 0.7971 |
| Deep Baseline | ✗ | $16 \times 16$ | **0.7007** | **0.8102** |
| Deep U-Net | ✓ | $16 \times 16$ | 0.6927 | 0.8033 |
