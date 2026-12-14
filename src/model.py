"""The input features and the three models.

All models receive:
  points   (batch, MAX_POINTS, 3)  x, y in 0..255 and pen_up (0 or 1)
  lengths  (batch,)                how many of those points are real
and return one score per category.
"""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

MAX_POINTS = 128
NUM_FEATURES = 5


def real_point_mask(lengths, size=MAX_POINTS):
    """True where a position holds a real point, False where it is padding."""
    positions = torch.arange(size, device=lengths.device)
    return positions[None, :] < lengths[:, None]


def make_features(points, lengths):
    """x, y, dx, dy, pen_up for every point (all roughly between -1 and 1)."""
    xy = points[..., :2] / 255.0
    movement = torch.zeros_like(xy)
    movement[:, 1:] = xy[:, 1:] - xy[:, :-1]
    features = torch.cat([xy, movement, points[..., 2:3]], dim=-1)
    return features * real_point_mask(lengths, points.shape[1])[..., None]


def cut_drawings(points, lengths, fraction):
    """Keep only the first `fraction` of every drawing, then re-centre and re-scale.

    This imitates a half-finished drawing. The demo also scales whatever is on the
    screen to 0..255, so training and testing must do the same after cutting.
    `fraction` is a number or a tensor with one value per drawing.
    """
    new_lengths = torch.ceil(lengths.float() * fraction).long().clamp(min=2)
    new_lengths = torch.minimum(new_lengths, lengths)
    mask = real_point_mask(new_lengths, points.shape[1])[..., None]

    xy = points[..., :2].float()
    low = torch.where(mask, xy, torch.full_like(xy, 1e9)).amin(dim=1, keepdim=True)
    high = torch.where(mask, xy, torch.full_like(xy, -1e9)).amax(dim=1, keepdim=True)
    size = (high - low).amax(dim=2, keepdim=True)
    scale = torch.where(size > 0, 255.0 / size, torch.ones_like(size))

    result = torch.zeros_like(points, dtype=torch.float32)
    result[..., :2] = (xy - low) * scale
    result[..., 2] = points[..., 2]
    last = (new_lengths - 1)[:, None]
    result[..., 2].scatter_(1, last, 1.0)          # the last visible point lifts the pen
    return result * mask, new_lengths


class SmallLSTM(nn.Module):
    """Baseline: one LSTM layer that reads the points from first to last."""

    def __init__(self, num_classes, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(NUM_FEATURES, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, points, lengths):
        features = make_features(points, lengths)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (last_hidden, _) = self.lstm(packed)    # memory after the last real point
        return self.classifier(last_hidden[-1])


class BiLSTM(nn.Module):
    """Two LSTM layers that read the drawing forwards AND backwards."""

    def __init__(self, num_classes, hidden=192, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(NUM_FEATURES, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden * 2, num_classes)

    def forward(self, points, lengths):
        features = make_features(points, lengths)
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=points.shape[1])
        average = outputs.sum(dim=1) / lengths[:, None]    # padding positions are zero
        return self.classifier(self.dropout(average))


class StrokeTransformer(nn.Module):
    """Transformer encoder: every point can look at every other point (self-attention)."""

    def __init__(self, num_classes, width=192, heads=4, layers=4, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(NUM_FEATURES, width)
        self.position = nn.Parameter(torch.randn(1, MAX_POINTS, width) / math.sqrt(width))
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=width * 2, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, num_classes)

    def forward(self, points, lengths):
        features = make_features(points, lengths)
        mask = real_point_mask(lengths, points.shape[1])
        x = self.embed(features) + self.position[:, :points.shape[1]]
        x = self.encoder(x, src_key_padding_mask=~mask)
        average = (x * mask[..., None]).sum(dim=1) / lengths[:, None]
        return self.classifier(self.norm(average))


MODELS = {"LSTM": SmallLSTM, "BiLSTM": BiLSTM, "Transformer": StrokeTransformer}


def build_model(name, num_classes):
    return MODELS[name](num_classes)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
