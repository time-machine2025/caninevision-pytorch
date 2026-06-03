from dogbreed.model import build_resnet50, trainable_parameters


def test_resnet50_classifier_shape_without_pretrained_weights():
    model = build_resnet50(num_classes=120, pretrained=False, freeze_backbone=True)

    assert model.fc.out_features == 120
    assert len(trainable_parameters(model)) == 2
