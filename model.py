"""
Ship a Model: From a Trained PyTorch Network to a Monitored Service

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - set_seed
# ---- provided: the delivery data (do not edit)
import numpy as np

FEATURES = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]


def load_deliveries(n=2400, seed=11, winter=0.0):
    """Past deliveries: six numbers per order, and 1 if it arrived late, 0 if on time.

    winter between 0 and 1 makes traffic heavier and rain more common, and rain matters more,
    the way it does in a winter month.
    """
    rs = np.random.RandomState(seed)
    distance = rs.gamma(2.0, 2.5, size=n)
    items = rs.randint(1, 12, size=n).astype(float)
    hour = rs.randint(8, 23, size=n).astype(float)
    rating = np.clip(rs.normal(4.6, 0.3, size=n), 1.0, 5.0)
    traffic = np.clip(rs.normal(0.4 + 0.3 * winter, 0.2, size=n), 0.0, 2.0)
    rain = (rs.rand(n) < 0.15 + 0.35 * winter).astype(float)
    rush = ((hour >= 17) & (hour <= 19)).astype(float)
    z = (-3.4 + 0.28 * distance + 0.06 * items + 1.4 * rush + 2.0 * traffic
         + (0.6 + 2.4 * winter) * rain - 1.2 * (rating - 4.6))
    late = (rs.rand(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.int64)
    X = np.column_stack([distance, items, hour, rating, traffic, rain]).astype(np.float32)
    return X, late
# ---- end provided


import random
import torch


def set_seed(seed):
    """Seed Python's random, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Step 2 - make_loader
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X, y, batch_size=64, seed=0, shuffle=True):
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.int64)
    dataset = TensorDataset(X, y)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator
    )

# Step 3 - DeliveryNet
import torch
from torch import nn
class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std buffers and returns 2 logits."""
    def __init__(self, mean, std, hidden=32):
        super().__init__()

        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))
        n_features = len(mean)

        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.layers(x)

# Step 4 - train_model
import numpy as np
import torch
from torch import nn


def train_model(X, y, seed=0, epochs=8, lr=1e-2, batch_size=64, hidden=32):
    """Seeded training of a DeliveryNet; returns (model, per-epoch mean losses)."""
    set_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    mean = X.mean(dim=0)
    std = X.std(dim=0, correction=0).clamp(min=1e-6)
    model = DeliveryNet(mean, std, hidden)
    loader = make_loader(X, y, batch_size, seed)


    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    epoch_losses = []
    for epoch in range(epochs):
        total_loss = 0.0
        total_samples = 0

        model.train()

        for xb, yb in loader:
            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)

        epoch_losses.append(total_loss / total_samples)

    return model, epoch_losses

# Step 5 - predict_proba
import numpy as np
import torch

def predict_proba(model, X):
    model.eval()

    X = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():
        logits = model(X)
        probs = torch.softmax(logits, dim=1)[:, 1]

    return probs.numpy()

# Step 6 - validate_request
def validate_request(payload):
    fields = {
        "distance_km": (0, 100, False),
        "driver_rating": (1, 5, False),
        "traffic_index": (0, 2, False),
        "items": (1, 50, True),
        "hour": (0, 23, True),
        "rain": (0, 1, True)
    }

    order = [
        "distance_km", "items", "hour",
        "driver_rating", "traffic_index", "rain"
    ]

    errors = []
    values = {}

    for field in order:
        if field not in payload or payload[field] is None:
            errors.append(f"missing: {field}")
            continue

        value = payload[field]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"not a number: {field}")
            continue

        low, high, whole = fields[field]

        if whole and not value.is_integer() if isinstance(value, float) else False:
            errors.append(f"not a whole number: {field}")
            continue

        if not low <= value <= high:
            errors.append(f"out of range: {field}")
            continue

        values[field] = float(value)

    for field in sorted(set(payload) - set(fields)):
        errors.append(f"unknown field: {field}")

    if errors:
        return None, errors

    row = [values[field] for field in order]
    return row, []

# Step 7 - save_artifact
import io
import torch

def save_artifact(model, metadata):
    buffer = io.BytesIO()
    artifact = {
        "state_dict": model.state_dict(),
        "hidden": model.layers[0].out_features,
        "metadata": dict(metadata)
    }

    torch.save(artifact, buffer)

    return buffer.getvalue()

# Step 8 - load_artifact
import io
import torch

def load_artifact(blob):
    buffer = io.BytesIO(blob)

    artifact = torch.load(buffer, weights_only=True)

    state_dict = artifact["state_dict"]
    hidden = artifact["hidden"]
    metadata = artifact["metadata"]

    mean = state_dict["mean"]
    std = state_dict["std"]

    model = DeliveryNet(mean, std, hidden)
    model.load_state_dict(state_dict)

    model.eval()

    return model, metadata

# Step 9 - export_model
import io
import torch

def export_model(model, example_input):
    model.eval()

    example_input = torch.tensor(example_input, dtype=torch.float32)

    with torch.no_grad():
        traced_model = torch.jit.trace(model, example_input)

    buffer = io.BytesIO()
    torch.jit.save(traced_model, buffer)

    return buffer.getvalue()

# Step 10 - batch_predict
def batch_predict(model, rows, max_batch=32):
    if not rows:
        return [], 0

    model.eval()
    probs = []
    calls = 0

    with torch.no_grad():
        for i in range(0, len(rows), max_batch):
            batch = torch.tensor(
                rows[i:i + max_batch],
                dtype=torch.float32
            )

            logits = model(batch)
            p = torch.softmax(logits, dim=1)[:, 1]

            probs.extend(p.tolist())
            calls += 1

    return probs, calls

# Step 11 - quantize_weights
import copy
import torch
from torch import nn

def quantize_weights(model, bits=8):
    quantized_model = copy.deepcopy(model)

    L = 2 ** (bits - 1) - 1

    float_bytes = 0
    quantized_bytes = 0

    with torch.no_grad():
        for layer in quantized_model.modules():
            if isinstance(layer, nn.Linear):
                w = layer.weight

                rows, cols = w.shape

                scale = w.abs().amax(dim=1, keepdim=True) / L
                scale = torch.where(scale == 0, 1.0, scale)

                w.copy_(
                    torch.clamp(
                        torch.round(w / scale),
                        -L,
                        L
                    ) * scale
                )

                float_bytes += w.numel() * 4
                quantized_bytes += (w.numel() * bits) // 8
                quantized_bytes += rows * 4

                if layer.bias is not None:
                    float_bytes += layer.bias.numel() * 4
                    quantized_bytes += layer.bias.numel() * 4

    size = {
        "float_bytes": float_bytes,
        "quantized_bytes": quantized_bytes,
        "ratio": round(float_bytes / quantized_bytes, 2)
    }

    return quantized_model, size

# Step 12 - drift_report
import numpy as np

def drift_report(reference, live, names, bins=10, threshold=0.2):
    psi = {}
    drifted = []

    reference = np.asarray(reference)
    live = np.asarray(live)

    for i, name in enumerate(names):
        ref = reference[:, i]
        cur = live[:, i]

        unique = np.unique(ref)

        if len(unique) <= bins:
            ref_counts = np.array([(ref == v).sum() for v in unique])
            live_counts = np.array([(cur == v).sum() for v in unique])

            # Extra bucket for unseen live values
            ref_counts = np.append(ref_counts, 0)
            live_counts = np.append(
                live_counts,
                sum(~np.isin(cur, unique))
            )

        else:
            edges = np.unique(
                np.quantile(ref, np.linspace(0, 1, bins + 1))
            )

            # Assign values to buckets using inner edges
            ref_idx = np.searchsorted(edges[1:-1], ref, side="right")
            live_idx = np.searchsorted(edges[1:-1], cur, side="right")

            n_buckets = len(edges) - 1

            ref_counts = np.bincount(ref_idx, minlength=n_buckets)
            live_counts = np.bincount(live_idx, minlength=n_buckets)

        r = ref_counts / len(ref)
        l = live_counts / len(cur)

        r = np.clip(r, 1e-6, None)
        l = np.clip(l, 1e-6, None)

        value = np.sum((l - r) * np.log(l / r))

        psi[name] = round(float(value), 4)

        if value > threshold:
            drifted.append(name)

    return {
        "psi": psi,
        "drifted": drifted
    }

# Step 13 - shadow_compare
import numpy as np

def shadow_compare(prod_probs, cand_probs, labels,
                   min_labeled=200, min_gain=0.01, threshold=0.5):

    prod_probs = np.asarray(prod_probs)
    cand_probs = np.asarray(cand_probs)
    labels = np.asarray(labels)

    prod_pred = prod_probs >= threshold
    cand_pred = cand_probs >= threshold

    agreement = float(np.mean(prod_pred == cand_pred))

    mask = ~np.isnan(labels)
    labeled = int(mask.sum())

    if labeled < min_labeled:
        return {
            "agreement": agreement,
            "labeled": labeled,
            "prod_accuracy": None,
            "cand_accuracy": None,
            "decision": "hold"
        }

    y = labels[mask]

    prod_accuracy = float(np.mean(prod_pred[mask] == y))
    cand_accuracy = float(np.mean(cand_pred[mask] == y))

    decision = (
        "promote"
        if cand_accuracy - prod_accuracy >= min_gain
        else "reject"
    )

    return {
        "agreement": agreement,
        "labeled": labeled,
        "prod_accuracy": prod_accuracy,
        "cand_accuracy": cand_accuracy,
        "decision": decision
    }

