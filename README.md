# U-Net Skip Connections on Oxford-IIIT Pet

**한국어** · [English](README_EN.md)

## Overview

U-Net을 직접 구현해 보고, Encoder에서 해상도를 줄일 때 잃기 쉬운 세부 정보를 Skip Connection이 얼마나 보완해 주는지 확인하고 싶었다. 특히 동물의 귀나 꼬리처럼 가늘고 작은 부분이 예측 마스크에 어떻게 나타나는지 살펴봤다.

Oxford-IIIT Pet 데이터로 사진 속 동물과 배경을 구분하는 Image Segmentation을 실습했다. 먼저 Skip Connection이 없는 Encoder–Decoder를 구현하고, 여기에 Skip Connection을 추가한 U-Net과 예측 마스크를 비교했다.

두 모델의 Mean IoU 차이는 0.0040이었다. 입력을 32 × 32까지 줄여도 동물의 형태를 복원할 만한 정보가 충분히 남아 있을 수 있다고 생각했다. 그래서 두 모델 모두 Pooling을 한 번 더 적용해 16 × 16까지 줄인 뒤 같은 비교를 반복했다.

[실습 노트북](notebooks/01_unet_pet_segmentation.ipynb) · [학습 기록](results/training_history.csv) · [테스트 결과](results/test_metrics.csv)

## 1. Binary Segmentation

Oxford-IIIT Pet의 Trimap에는 동물 영역, 배경, 둘 사이의 경계가 표시되어 있다. 이번 실습에서는 동물에 해당하는 픽셀만 1로 두고 배경과 경계는 모두 0으로 바꿨다.

![원본 이미지, 세 종류의 픽셀을 구분한 Trimap, 학습에 사용한 이진 마스크](results/figures/dataset_trimap.png)

이미지와 정답 마스크를 각각 128 × 128로 맞췄다. 이미지에는 Bilinear Interpolation을 사용했고, 마스크는 서로 다른 레이블이 섞이지 않도록 Nearest Neighbor Interpolation으로 크기를 조절했다.

## 2. Encoder–Decoder & U-Net

Baseline에서는 Encoder가 128 × 128 이미지를 두 번의 Max Pooling으로 32 × 32까지 줄인다. Decoder는 이 지점의 Feature Map만 받아 두 번의 Transposed Convolution으로 원래 해상도의 마스크를 만든다.

U-Net에서는 Pooling 직전의 Feature Map을 따로 저장했다. Decoder에서 해상도를 키울 때마다 같은 해상도의 Encoder 출력을 채널 방향으로 이어 붙였다.

```python
d1 = self.up1(b)
d1 = torch.cat([d1, e2], dim=1)
d1 = self.dec1(d1)
```

첫 번째 Upsampling을 거친 `d1`과 Encoder에서 가져온 `e2`는 각각 64 × 64 크기의 채널을 64개씩 갖는다. 두 출력을 이어 붙이면 채널 수가 128개가 되므로 Decoder의 첫 번째 ConvBlock도 입력 채널을 64개에서 128개로 늘렸다.

이 과정에서 Upsampling과 Skip Connection이 각각 어떤 역할을 하는지 이해했다. Upsampling으로 가로와 세로를 두 배로 늘리고, Skip Connection으로 Pooling 전에 같은 위치에서 추출한 특징을 가져와 마스크를 복원한다.

## 3. Prediction Masks

아래는 첫 번째 실험에서 같은 테스트 이미지에 대해 두 모델이 예측한 결과다. 왼쪽부터 원본, 정답, Baseline, U-Net 순서이고 흰색이 동물 영역이다.

![테스트 이미지 네 장에 대한 정답 마스크와 Baseline, U-Net의 예측](results/figures/shallow_predictions.png)

세 번째 사진에서 U-Net은 고양이의 양쪽 귀를 Baseline보다 뾰족하게 표현했다. 다만 정답 마스크에서 왼쪽으로 길게 이어진 꼬리는 두 모델 모두 온전히 복원하지 못했다. 두 번째 사진에서는 U-Net이 고양이 왼쪽의 배경까지 동물로 예측했다.

## 4. Results

공식 `trainval` 3,680장으로 학습하고 `test` 3,669장으로 평가했다. 네 모델 모두 `BCEWithLogitsLoss`와 Adam을 사용했고, learning rate는 0.001, batch size는 16으로 설정했다. Sigmoid를 거친 값이 0.5 이상인 픽셀을 동물로 분류했다.

예측 영역과 정답 영역이 겹치는 정도를 이미지별로 계산한 뒤 전체 테스트 이미지에 대해 평균을 냈다. IoU는 교집합의 넓이를 합집합의 넓이로 나눈 값이고, Dice는 교집합 넓이의 두 배를 두 영역의 넓이 합으로 나눈 값이다.

| Bottleneck | Model | Epochs | Mean IoU | Mean Dice |
| --- | --- | ---: | ---: | ---: |
| 32 × 32 | Baseline | 20 | 0.6863 | 0.8004 |
| 32 × 32 | U-Net | 20 | 0.6823 | 0.7971 |
| 16 × 16 | Deep Baseline | 10 | 0.7007 | 0.8102 |
| 16 × 16 | Deep U-Net | 10 | 0.6927 | 0.8033 |

[네 모델의 Mean IoU와 Mean Dice 그래프](results/figures/result_summary.png)

16 × 16까지 줄인 두 번째 실험에서도 Deep Baseline의 Mean IoU가 0.0080 높았다. **두 실험 모두 Skip Connection을 추가했을 때 전체 동물 영역의 평균 IoU와 Dice가 높아지지는 않았다.**

각 모델은 한 번씩만 학습했다. 두 실험 사이에는 모델의 깊이와 학습 횟수가 함께 바뀌었고, 같은 깊이에서도 U-Net은 채널을 이어 붙이면서 Decoder의 파라미터 수가 늘었다. 이 결과만으로 두 구조의 우열을 판단하기는 어렵다.

처음 관심을 둔 부분은 귀나 꼬리의 윤곽이었다. 꼬리가 끊겨도 몸통이 잘 맞으면 전체 IoU는 높을 수 있다. 세부 형태를 얼마나 잘 복원했는지 확인하려면 윤곽 주변의 픽셀을 따로 평가할 필요가 있다.

## Run

저장소 최상위 폴더에서 아래 명령을 실행한 뒤 [노트북](notebooks/01_unet_pet_segmentation.ipynb)의 셀을 순서대로 실행한다.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

데이터는 `data/`에 자동으로 내려받는다. 노트북을 다시 실행하면 `results/`의 그래프와 CSV가 새 결과로 바뀐다. 원래 실험에서는 난수 시드를 고정하지 않아 실행할 때마다 결과가 달라질 수 있다.
