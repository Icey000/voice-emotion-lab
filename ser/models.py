"""Classifiers for the cached [channel, mel, time] features."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .cache import LABELS, SHAPE


STRIDES = {"scratch": 16, "scratch_wide": 16, "resnet18": 32, "cnn14": 32}


def build_model(name, pool="mean"):
    if pool not in ("mean", "masked"):
        raise ValueError(f"Unknown pooling: {pool}")
    if name == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    elif name == "cnn14":
        model = Cnn14()
    elif name in ("scratch", "scratch_wide"):
        layers = []
        incoming = 1
        width = 32 if name == "scratch" else 64
        for channels in (width, width * 2, width * 4, width * 8):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(incoming, channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ])
                incoming = channels
            layers.append(nn.MaxPool2d(2))
        # Preserve numeric state_dict keys used by first-round checkpoints.
        model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Dropout(0.3), nn.Linear(incoming, len(LABELS)))
    else:
        raise ValueError(f"Unknown model: {name}")
    model.pool_mode = pool
    return model


def masked_input(x, mask, stride):
    if mask is None or mask.dtype != torch.bool or mask.shape != (x.size(0), x.size(-1)):
        raise ValueError("Masked pooling requires a boolean [batch, time] mask")
    # Give the convolutional trunk a consistent right boundary. Complete the last
    # stride window so a partially valid window still has an output bin.
    frames = SHAPE[-1]
    if mask.size(-1) > frames:
        positions = torch.arange(1, mask.size(-1) + 1, device=mask.device)
        frames = max(frames, int((mask * positions).amax().item()))
    width = ((frames + stride - 1) // stride) * stride
    x, mask = x[..., :width], mask[..., :width]
    x = x.masked_fill(~mask[:, None, None, :], 0)
    padding = width - mask.size(-1)
    if padding:
        x = F.pad(x, (0, padding))
        mask = F.pad(mask, (0, padding), value=False)
    return x, mask.reshape(mask.size(0), -1, stride).any(dim=-1)


def temporal_pool(x, mask=None, *, include_max=False):
    x = x.mean(dim=-2)
    if mask is None:
        mean = x.mean(dim=-1)
        return mean + x.amax(dim=-1) if include_max else mean
    valid = mask[:, None, :]
    mean = x.masked_fill(~valid, 0).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
    if not include_max:
        return mean
    maximum = x.masked_fill(~valid, -torch.inf).amax(dim=-1)
    return mean + maximum.masked_fill(~valid.any(dim=-1), 0)


# Cnn14_16k topology and checkpoint keys follow Qiuqiang Kong's PANNs.
# https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT, see LICENSE-PANNs).
class ConvBlock(nn.Module):
    def __init__(self, incoming, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(x)), inplace=True)


class Cnn14(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        incoming = 1
        for index, channels in enumerate((64, 128, 256, 512, 1024, 2048), 1):
            self.add_module(f"conv_block{index}", ConvBlock(incoming, channels))
            incoming = channels
        self.fc1 = nn.Linear(incoming, incoming)
        self.fc_audioset = nn.Linear(incoming, len(LABELS))

    def forward(self, x, mask=None):
        x = self.bn0(x.transpose(1, 2)).transpose(1, 2)
        for index in range(1, 7):
            x = getattr(self, f"conv_block{index}")(x)
            if index < 6:
                x = F.avg_pool2d(x, 2)
            x = F.dropout(x, p=0.2, training=self.training)
        x = temporal_pool(x, mask, include_max=True)
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc_audioset(F.relu(self.fc1(x), inplace=True))


def classification_head(model, name):
    if name == "resnet18":
        return model.fc
    if name == "cnn14":
        return model.fc_audioset
    return model[-1]


def forward(model, name, x, mask=None):
    masked = model.pool_mode == "masked"
    if masked:
        x, mask = masked_input(x, mask, STRIDES[name])
    else:
        mask = None

    if name == "cnn14":
        return model(x, mask)
    if name == "resnet18":
        x = x.expand(-1, 3, -1, -1)
        if not masked:
            return model(x)
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
        return model.fc(temporal_pool(x, mask))
    if not masked:
        return model(x)
    for layer in list(model)[:-4]:
        x = layer(x)
    return model[-1](model[-2](temporal_pool(x, mask)))


def load_backbone(model, name, weights):
    head = "fc_audioset" if name == "cnn14" else "fc"
    skip = (f"{head}.", "spectrogram_extractor.", "logmel_extractor.", "spec_augmenter.")
    backbone = {key: tensor for key, tensor in weights.items() if not key.startswith(skip)}
    missing, extra = model.load_state_dict(backbone, strict=False)
    if set(missing) != {f"{head}.weight", f"{head}.bias"} or extra:
        raise ValueError(f"Unexpected pretrained backbone keys: missing={missing}, extra={extra}")


def load_model(path, stats_sha, *, expected=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["labels"] != LABELS or data["stats_sha256"] != stats_sha:
        raise ValueError("Weights use different labels or preprocessing statistics")
    if expected and any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Checkpoint metadata does not match the recorded run: {path}")
    name = data["arch"] if "arch" in data else data["model"]
    model = build_model(name, data.get("pool", "mean"))
    model.load_state_dict(data["weights"], strict=True)
    return name, model.eval(), data["purpose"]
