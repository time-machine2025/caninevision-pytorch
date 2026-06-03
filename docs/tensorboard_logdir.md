# TensorBoard Log Directory

`SummaryWriter(log_dir="...")` writes event files.
`tensorboard --logdir ...` reads event files.

Both paths must point to the same directory.

For this project:

```bash
PYTHONPATH=src python -m dogbreed.train --output-dir outputs/resnet50
tensorboard --logdir outputs/resnet50/tensorboard --port 6006
```

If TensorBoard opens but does not show new charts, check:

- The training process wrote event files under the same `logdir`.
- You did not start TensorBoard from another working directory with a different relative path.
- The browser is showing the port you just started.
- The writer was closed or flushed.
