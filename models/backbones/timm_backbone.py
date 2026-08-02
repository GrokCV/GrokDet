"""Local timm feature-extraction wrapper."""

import torch.nn as nn


class TIMMBackbone(nn.Module):
    """Create a timm feature model without depending on MMPreTrain."""

    def __init__(self, model_name, features_only=True, pretrained=False,
                 checkpoint_path='', in_channels=3, **kwargs):
        super().__init__()
        try:
            import timm
        except ImportError as error:
            raise ImportError(
                'TIMMBackbone requires optional dependency "timm". '
                'Install it with `pip install timm`; MMPreTrain is not needed.'
            ) from error
        if not features_only:
            raise ValueError('TIMMBackbone requires features_only=True')
        self.timm_model = timm.create_model(
            model_name=model_name, features_only=True, pretrained=pretrained,
            checkpoint_path=checkpoint_path, in_chans=in_channels, **kwargs)

    def forward(self, x):
        return tuple(self.timm_model(x))
