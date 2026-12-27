# Computer vision with CNNs

Image classification, object detection and segmentation with TensorFlow, PyTorch and YOLO.

## Classifying CIFAR-10 images

10 classes, 50,000 training and 10,000 test images of 32×32 pixels.

| Model | Notebook | Epochs | Test accuracy |
| --- | --- | ---: | ---: |
| My CNN, trained from scratch | [cifar10_ann_vs_cnn](cifar10_ann_vs_cnn.ipynb) | 10 | 69.3% |
| YOLO11n-cls, pretrained | [cifar10_yolo11_classification](cifar10_yolo11_classification.ipynb) | 30 | **76.7%** |

The first notebook also trains a fully connected network. It only reached 46.6% on its own training data after 5 epochs, which shows why convolutions matter for images.

My CNN finds cats hardest (F1 score 0.49) and cars and ships easiest (0.80).

## Finding pedestrians

[pedestrian_detection](pedestrian_detection.ipynb) uses the Penn-Fudan dataset: 170 street photos, 30 of them for validation.

| Task | Model | Validation result |
| --- | --- | --- |
| One or several people? | Small CNN from scratch | 56.7% accuracy |
| Draw a box around each person | Faster R-CNN, pretrained | loss 0.094 after 2 epochs |
| Outline each person | Mask R-CNN, pretrained | loss 0.232 after 2 epochs |

The small CNN is barely better than guessing: 140 training photos are not enough to learn from scratch. The pretrained models learned quickly from the same photos. The losses belong to different tasks, so they cannot be compared with each other. A next step would be to measure mAP.

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

The datasets download automatically. A GPU is recommended. I used Google Colab.

## Credits

The detection part follows the [TorchVision fine-tuning tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html). Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/).
