# U-Net Skip Connections on Oxford-IIIT Pet

[한국어](README.md) · **English**

## Overview

I implemented U-Net to see how much spatial detail skip connections could recover as the encoder reduced the resolution of an image. I was especially interested in how small or narrow features, such as ears and tails, would appear in the predicted masks.

I used the Oxford-IIIT Pet dataset to separate animals from the background. I first built an encoder–decoder without skip connections, then added them to build a U-Net and compared the masks from the two models.

The difference in mean IoU was 0.0040. I thought the 32 × 32 bottleneck might still retain enough information for the baseline to recover the animal’s shape. To explore that possibility, I added one more pooling stage to both networks and repeated the comparison with a 16 × 16 bottleneck.

[Notebook](notebooks/01_unet_pet_segmentation.ipynb) · [Training history](results/training_history.csv) · [Test results](results/test_metrics.csv)

## 1. Binary Segmentation

The Oxford-IIIT Pet trimaps distinguish the animal, the background and an uncertain region along the boundary. I assigned 1 to the animal and 0 to both the background and the boundary region.

![Original image, three-label trimap and binary training mask](results/figures/dataset_trimap.png)

I resized the images and masks to 128 × 128. I used bilinear interpolation for the images and nearest-neighbor interpolation for the masks to keep the class labels intact.

## 2. Encoder–Decoder & U-Net

In the baseline, two max pooling layers reduce the spatial dimensions from 128 × 128 to 32 × 32. The decoder takes the feature maps at this bottleneck as its only input and uses two transposed convolutions to restore the original resolution.

For U-Net, I saved the encoder feature maps just before each pooling layer. After each upsampling step, I concatenated the decoder output with the encoder features at the same resolution along the channel dimension.

```python
d1 = self.up1(b)
d1 = torch.cat([d1, e2], dim=1)
d1 = self.dec1(d1)
```

After the first upsampling step, `d1` and the corresponding encoder output `e2` each have 64 channels at a resolution of 64 × 64. Concatenation gives 128 channels, so I increased the input width of the first decoder block from 64 to 128 channels.

Implementing these steps helped me understand the roles of upsampling and skip connections. Upsampling doubles the height and width. The skip connection lets the decoder use features extracted at the same locations before pooling.

## 3. Prediction Masks

The first experiment produced the following predictions on the same four test images. The columns show the original image, ground truth, baseline prediction and U-Net prediction. White pixels represent the animal.

![Ground truth, baseline and U-Net masks for four test images](results/figures/shallow_predictions.png)

In the third row, U-Net gave the cat’s ears sharper tips than the baseline did. Both models missed part of the thin tail extending to the left. In the second row, U-Net also labeled a patch of background to the left of the cat as part of the animal.

## 4. Results

I trained on the 3,680 images in the official `trainval` split and evaluated on the 3,669 images in `test`. All four models used `BCEWithLogitsLoss`, Adam, a learning rate of 0.001 and a batch size of 16. I labeled a pixel as part of the animal if its sigmoid output was at least 0.5.

I computed the overlap between the prediction and ground truth for each image, then averaged the scores across the test set. IoU divides the area of the intersection by the area of the union. Dice divides twice the intersection area by the sum of the two mask areas.

| Bottleneck | Model | Epochs | Mean IoU | Mean Dice |
| --- | --- | ---: | ---: | ---: |
| 32 × 32 | Baseline | 20 | 0.6863 | 0.8004 |
| 32 × 32 | U-Net | 20 | 0.6823 | 0.7971 |
| 16 × 16 | Deep Baseline | 10 | 0.7007 | 0.8102 |
| 16 × 16 | Deep U-Net | 10 | 0.6927 | 0.8033 |

[Mean IoU and Dice for all four models](results/figures/result_summary.png)

With a 16 × 16 bottleneck, the deep baseline scored 0.0080 higher in mean IoU than the deep U-Net. **Adding skip connections did not improve mean IoU or Dice for the full animal mask in either experiment.**

I trained each model once. Both the network depth and the number of epochs changed between experiments. Even at the same depth, concatenating feature maps increased the number of decoder parameters in U-Net. These runs give limited evidence about which architecture would perform better across repeated trials.

My original interest was in the outlines of ears and tails. A model can miss part of a tail and still get a high IoU if it segments the body well. Evaluating pixels near the contour separately would give a more direct measure of how well each model recovers those details.

## Run

Run these commands from the repository root, then open the [notebook](notebooks/01_unet_pet_segmentation.ipynb) and run its cells in order.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

The notebook downloads the dataset to `data/`. Rerunning it overwrites the plots and CSV files in `results/`. The original experiment used no fixed random seed, so results can vary.
