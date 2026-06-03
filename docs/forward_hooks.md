# Forward Hooks

PyTorch forward hooks let us observe a layer while the model runs normally.

In this project, `extract_features.py` registers a hook on `model.avgpool`.
When a batch passes through ResNet50, the hook receives:

- `module`: the layer that triggered the hook
- `inputs`: the tuple of tensors passed into that layer
- `output`: the tensor returned by that layer

For ResNet50:

- `avgpool_input` is the spatial feature map before global average pooling.
- `avgpool_output` is the compact feature tensor that is normally flattened before the final classifier.

This is useful when you want to reuse the pretrained CNN as a feature extractor,
train a smaller downstream classifier, inspect intermediate representations, or
cache expensive image features.
