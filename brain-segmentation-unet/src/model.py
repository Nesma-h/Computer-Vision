"""Model factory for binary brain MRI segmentation."""
import segmentation_models_pytorch as smp


def build_model(encoder_name="resnet34", encoder_weights="imagenet"):
    """Build a one-channel-input, one-logit-output U-Net."""
    weights = None if encoder_weights in (None, "none", "None") else encoder_weights
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=weights,
        in_channels=1,
        classes=1,
        activation=None,  # Return logits; sigmoid is applied in loss/metrics.
    )
