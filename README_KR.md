<p align="center">
  <a href="README.md">English</a> |
  <b>한국어</b>
</p>

# U-Net Skip Connection
### Oxford-IIIT Pet Binary Segmentation

Oxford-IIIT Pet dataset을 이용하여 binary semantic segmentation을 구현하고,  
**U-Net의 skip connection이 segmentation 성능을 실제로 개선하는지** 비교했다.

이 프로젝트에서 확인하고자 한 질문은 다음과 같다.

> **Encoder에서 spatial information이 손실될 때,  
> high-resolution feature를 skip connection으로 decoder에 전달하면 segmentation 성능이 실제로 향상되는가?**

먼저 bottleneck resolution이 $32 \times 32$인 간단한 Encoder–Decoder와 U-Net을 비교했다.

예상과 달리 두 model의 성능 차이는 거의 나타나지 않았다.

이에

> **Bottleneck의 spatial resolution이 너무 높아 skip connection이 보완해야 할 spatial information loss가 충분히 크지 않은 것이 아닐까?**

라는 추가 가설을 세웠고, pooling stage를 하나 더 추가하여 bottleneck을 $16 \times 16$까지 압축한 Deep Baseline과 Deep U-Net을 다시 비교했다.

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

<p align="center">
  <img src="results/figures/dataset_trimap.png" width="850">
</p>

---

## 2. Baseline Encoder–Decoder

먼저 skip connection이 없는 간단한 Encoder–Decoder를 구현했다.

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

Baseline에서는 decoder가 encoder의 intermediate feature를 직접 전달받지 않는다.

따라서 segmentation mask를 복원하기 위해 bottleneck representation에 포함된 정보만을 사용한다.

---

## 3. U-Net with Skip Connections

U-Net에서는 encoder의 intermediate feature map을 동일한 spatial resolution을 가지는 decoder feature에 직접 연결했다.

예를 들어 첫 번째 decoder stage에서 upsampling된 feature의 shape은

$$
[B, 64, 64, 64]
$$

이고, encoder에서 저장한 feature 역시

$$
[B, 64, 64, 64]
$$

이다.

두 tensor를 channel dimension으로 concatenate하면

$$
[B, 128, 64, 64]
$$

가 된다.

PyTorch에서는 다음과 같이 구현했다.

```python
d1 = torch.cat([d1, e2], dim=1)
```

전체 구조는 다음과 같다.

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

$$
p = \sigma(z)
$$

를 계산한 뒤,

$$
\hat{y}
=
\begin{cases}
1 & p \ge 0.5 \\
0 & p < 0.5
\end{cases}
$$

를 이용하여 binary segmentation mask를 생성했다.

---

## 5. Evaluation Metrics

Segmentation 성능은 Mean IoU와 Mean Dice coefficient를 사용하여 평가했다.

Prediction mask를 $\hat{Y}$, ground truth를 $Y$라고 하면 IoU는

$$
\mathrm{IoU}
=
\frac{|\hat{Y} \cap Y|}
{|\hat{Y} \cup Y|}
$$

로 정의했다.

Dice coefficient는

$$
\mathrm{Dice}
=
\frac{2|\hat{Y} \cap Y|}
{|\hat{Y}| + |Y|}
$$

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

두 model의 차이는 매우 작았으며 qualitative result에서도 U-Net이 일관되게 더 좋은 segmentation mask를 생성한다고 판단하기 어려웠다.

<p align="center">
  <img src="results/figures/shallow_predictions.png" width="950">
</p>

Prediction을 살펴보면 두 model 모두 pet의 전체적인 위치와 silhouette는 비교적 잘 복원했다.

그러나 background의 일부를 pet으로 판단하는 false positive, 다리나 꼬리와 같은 얇은 구조의 손실, 부정확한 boundary 등이 공통적으로 나타났다.

---

## 7. Additional Ablation: Stronger Spatial Compression

첫 번째 결과를 바탕으로 다음 가설을 세웠다.

> **기존 Encoder가 너무 얕기 때문에 bottleneck에서도 spatial information이 충분히 남아 있으며, 이 때문에 skip connection의 장점이 작게 나타난 것이 아닐까?**

기존 architecture에서는 두 번의 pooling을 수행했다.

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32  ← Bottleneck
```

추가 실험에서는 pooling stage를 하나 더 추가했다.

```text
128 × 128
    ↓
64 × 64
    ↓
32 × 32
    ↓
16 × 16  ← Bottleneck
```

Deep architecture의 channel progression은 다음과 같이 설정했다.

```text
Encoder

3 → 32 → 64 → 128 → 256
```

Decoder에서는 반대로 channel을 감소시켰다.

```text
Decoder

256 → 128 → 64 → 32 → 1
```

Deep Baseline과 Deep U-Net은 동일한 encoder/decoder depth와 bottleneck resolution을 사용했다.

Deep U-Net에서만 다음 세 skip connection을 추가했다.

```text
32 × 32   encoder feature → decoder
64 × 64   encoder feature → decoder
128 × 128 encoder feature → decoder
```

두 deep model은 동일한 optimizer, learning rate, loss function을 사용하여 각각 10 epochs 동안 학습했다.

---

## 8. Deep Architecture Results

전체 test set에 대한 결과는 다음과 같았다.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

Spatial compression을 더 강하게 만든 뒤에도 skip connection을 사용한 Deep U-Net이 Deep Baseline보다 높은 성능을 보이지 않았다.

전체 결과를 정리하면 다음과 같다.

| Model | Mean IoU | Mean Dice |
|---|---:|---:|
| Baseline | 0.6863 | 0.8004 |
| U-Net | 0.6823 | 0.7971 |
| Deep Baseline | **0.7007** | **0.8102** |
| Deep U-Net | 0.6927 | 0.8033 |

<p align="center">
  <img src="results/figures/result_summary.png" width="900">
</p>

이번 실행에서는 Deep architecture가 각각의 shallow architecture보다 높은 score를 기록했다.

다만 shallow model과 deep model은 training epoch을 포함해 모든 실험 조건이 완전히 동일하지 않았으므로, 이 결과만으로 **depth 증가 자체가 성능 향상의 원인이라고 단정하지는 않았다.**

---

## 9. Results Summary

이번 실험에서 처음 기대했던 결과는 다음과 같았다.

```text
Baseline
    ↓
spatial information loss

U-Net + Skip Connection
    ↓
high-resolution feature 전달

→ 더 정확한 segmentation
```

그러나 실제 결과는 달랐다.

```text
Shallow Baseline ≈ Shallow U-Net

        ↓

"Spatial compression이 약해서 그런가?"

        ↓

16×16 bottleneck으로 추가 ablation

        ↓

Deep Baseline ≈ Deep U-Net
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

> **이번 실험에서는 skip connection 자체에 의한 명확한 성능 향상을 관찰하지 못했다.  
> 예상과 다른 결과를 그대로 받아들이고 추가 ablation을 통해 원인을 탐색했다는 점을 프로젝트의 핵심 결과로 정리했다.**
