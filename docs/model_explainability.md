# Model Explainability

`dogbreed.explain` creates a Grad-CAM style overlay for one image.

It hooks into `model.layer4`, computes gradients for the selected target class,
and produces:

- `*_heatmap.png`: class activation heatmap
- `*_gradcam.png`: heatmap overlaid on the original image

Example:

```bash
PYTHONPATH=src python -m dogbreed.explain \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --image ../mycode/4.1/test/000621fb3cbb32d8935728e48679680e.jpg \
  --output-dir outputs/explanations
```

This is a lightweight interpretability tool. It is not meant to prove causality,
but it is very useful for sanity-checking whether the model is focusing on the
dog rather than the background.
