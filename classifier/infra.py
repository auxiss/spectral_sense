from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def _load_classifier():
    from classifier.model import Net

    device = "cpu"
    checkpoint = torch.load(
        Path(__file__).with_name("baseline.pt"),
        map_location=device,
        weights_only=True,
    )
    classes = checkpoint["classes"]
    model = Net(len(classes), use_scale=checkpoint["use_scale"]).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, checkpoint, classes, device


def classify_window(iq):
    iq = np.asarray(iq)
    if iq.ndim != 1 or len(iq) not in (1024, 2048):
        raise ValueError("Expected one 1024- or 2048-sample complex IQ window")

    scale = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("IQ window must have finite, non-zero power")

    model, checkpoint, classes, device = _load_classifier()
    x = np.stack((iq.real / scale, iq.imag / scale)).astype(np.float32)
    mean, std = checkpoint["stats"]
    log_scale = np.log10(scale + 1e-12)
    s = torch.tensor([[(log_scale - mean) / std]], dtype=torch.float32, device=device)

    with torch.inference_mode():
        logits = model(torch.from_numpy(x).unsqueeze(0).to(device), s)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    best = int(probs.argmax())
    return classes[best], float(probs[best]), dict(zip(classes, probs))
