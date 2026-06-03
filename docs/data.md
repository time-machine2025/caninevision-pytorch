# Data

This project expects the Kaggle Dog Breed Identification dataset layout:

```text
data/
├── labels.csv
├── sample_submission.csv
├── train/
│   ├── 000bec180eb18c7604dcecc8fe0dba07.jpg
│   └── ...
└── test/
    ├── 000621fb3cbb32d8935728e48679680e.jpg
    └── ...
```

The repository does not track the image files. Download them from Kaggle and pass
the directory with `--data-dir`.

In this workspace, the default command points to:

```text
../mycode/4.1
```
