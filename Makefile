.PHONY: help test check-data train tensorboard submission features plot-metrics

help:
	@echo "Available commands:"
	@echo "  make test        Run unit tests"
	@echo "  make check-data  Inspect local Kaggle data layout"
	@echo "  make train       Train ResNet50 transfer-learning baseline"
	@echo "  make tensorboard Start TensorBoard for the default run"
	@echo "  make submission  Generate Kaggle submission from best checkpoint"
	@echo "  make features    Extract avgpool features from validation split"
	@echo "  make plot-metrics Plot metrics.json as a README-ready PNG"

test:
	PYTHONPATH=src pytest -q

check-data:
	PYTHONPATH=src python -m dogbreed.inspect_data --data-dir ../mycode/4.1

train:
	bash scripts/train.sh

tensorboard:
	bash scripts/tensorboard.sh

submission:
	bash scripts/make_submission.sh

features:
	bash scripts/extract_features.sh

plot-metrics:
	bash scripts/plot_metrics.sh
