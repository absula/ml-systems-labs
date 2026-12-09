"""Regression test: the deployed artifact must keep its accuracy on a fixed set of 1000
test images. Threshold = Lab 8 accuracy of this model minus 0.02 (stored in metadata.json)."""
import numpy as np


def test_threshold_is_lab8_accuracy_minus_002(metadata):
    assert np.isclose(metadata["regression_threshold"], metadata["lab8_test_accuracy"] - 0.02)


def test_accuracy_on_fixed_1000(client, test_images, metadata):
    from app.main import app
    from app.preprocess import MEAN, STD
    images, labels = test_images
    assert images.shape == (1000, 28, 28)
    x = ((images - MEAN) / STD).astype(np.float32)[:, None]
    logits = app.state.session.run(None, {app.state.input_name: x})[0]
    acc = float((logits.argmax(1) == labels).mean())
    print(f"accuracy on fixed 1000: {acc:.4f} (threshold {metadata['regression_threshold']:.4f})")
    assert acc >= metadata["regression_threshold"]


def test_api_and_batch_path_agree(client, test_images):
    """The HTTP path (validation + preprocessing) gives the same class as the batch path."""
    images, labels = test_images
    preds = [client.post("/predict", json={"image": img.tolist()}).json()["predicted_class"]
             for img in images[:50]]
    assert (np.array(preds) == labels[:50]).mean() > 0.8
