# Results

This page records the current baseline result for the Kaggle Dog Breed
Identification pipeline.

## Baseline: Frozen ResNet50 Classifier

Configuration:

- Model: ResNet50
- Weights: ImageNet pretrained
- Trainable parameters: final fully connected classifier only
- Input size: 224 x 224
- Train/validation split: stratified 90/10 split
- Train images: 9,199
- Validation images: 1,023
- Classes: 120
- Epochs: 5
- Batch size: 32
- Learning rate: 0.001
- Device used in this run: Apple MPS

Command:

```bash
PYTHONPATH=src conda run -n dl python -m dogbreed.train \
  --data-dir ../mycode/4.1 \
  --output-dir outputs/resnet50-real \
  --batch-size 32 \
  --epochs 5 \
  --image-size 224 \
  --num-workers 0 \
  --lr 0.001 \
  --log-interval 50
```

Validation metrics:

| Epoch | Train loss | Train top-1 | Train top-5 | Valid loss | Valid top-1 | Valid top-5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.1991 | 0.3868 | 0.6430 | 1.5943 | 0.7537 | 0.9433 |
| 2 | 1.8393 | 0.6072 | 0.8400 | 0.9753 | 0.7889 | 0.9570 |
| 3 | 1.5484 | 0.6372 | 0.8514 | 0.7797 | 0.8113 | 0.9599 |
| 4 | 1.3667 | 0.6597 | 0.8711 | 0.6927 | 0.8231 | 0.9677 |
| 5 | 1.2846 | 0.6792 | 0.8774 | 0.6463 | 0.8231 | 0.9687 |

Best validation top-1 accuracy:

```text
0.8231
```

The training curve used in the README is generated from:

```text
outputs/resnet50-real/metrics.json
```

and saved as:

```text
docs/assets/real_training_curves.png
```

## Notes

The backbone is frozen in this baseline. Further improvement should come from:

- Fine-tuning `layer4`
- Training for more epochs with a scheduler
- Trying stronger augmentation
- Adding test-time augmentation
- Trying a stronger backbone such as EfficientNet or ConvNeXt
