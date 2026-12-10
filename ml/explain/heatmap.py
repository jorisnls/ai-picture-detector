"""One-pass heatmaps for the two app candidates (M5, D28). Needs torch -> Kaggle only (D6).

A `Model` bundles what ml.explain.run needs from either architecture:
- cells(x):  (N, g, g, D) spatial features that the final linear head reads
- w, b:      that head, so maps.cell_logits(cells, w, b) is the heatmap
- logits(x): the model's real output, for occlusion and for comparing with the map
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from transformers import CLIPVisionModelWithProjection

from ml.models import clip, resnet


@dataclass
class Model:
    name: str
    transform: Callable  # PIL image -> (3, 224, 224) tensor, exactly as in training/scoring
    cells: Callable[[np.ndarray], np.ndarray]
    w: np.ndarray
    b: float
    logits: Callable[[np.ndarray], np.ndarray]


def _run(fn, x: np.ndarray, device, batch_size: int) -> np.ndarray:
    out = []
    with torch.no_grad():
        for k in range(0, len(x), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x[k : k + batch_size])).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out.append(fn(xb).float().cpu().numpy())
    return np.concatenate(out)


def _layer4(net, x):
    for m in (net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3,
              net.layer4):  # fmt: skip
        x = m(x)
    return x  # (N, 2048, 7, 7); net.avgpool + net.fc turn this into the logit


def resnet_model(net, name: str = "resnet50_controlled", device=None, batch_size: int = 64):
    """CAM: the model's own fc applied per 7x7 cell. mean(map) == the logit exactly."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net.to(device).eval()
    return Model(
        name=name,
        transform=resnet.transforms("controlled", train=False),
        cells=lambda x: _run(lambda t: _layer4(net, t).permute(0, 2, 3, 1), x, device, batch_size),
        w=net.fc.weight[0].detach().cpu().numpy().astype(np.float32),
        b=float(net.fc.bias[0]),
        logits=lambda x: _run(lambda t: net(t)[:, 0], x, device, batch_size),
    )


def clip_model(encoder, w, b, name: str, device=None, batch_size: int = 64):
    """Patch-token map: each patch token through CLIP's final norm + projection, then the folded
    probe (probe.as_linear). The probe was trained on the CLS token, so this is an approximation
    whose faithfulness ml.explain.run measures against occlusion."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder.to(device).eval()
    vm = encoder.vision_model
    w_t = torch.as_tensor(np.asarray(w, dtype=np.float32), device=device)

    def cells(t):
        tokens = vm(pixel_values=t).last_hidden_state[:, 1:]  # drop CLS
        emb = encoder.visual_projection(vm.post_layernorm(tokens))
        g = int(round(emb.shape[1] ** 0.5))
        return emb.reshape(len(t), g, g, -1)

    return Model(
        name=name,
        transform=clip.TRANSFORM,
        cells=lambda x: _run(cells, x, device, batch_size),
        w=np.asarray(w, dtype=np.float32),
        b=float(b),
        logits=lambda x: _run(
            lambda t: encoder(pixel_values=t).image_embeds.float() @ w_t + b, x, device, batch_size
        ),
    )


def randomized(model: Model, net_or_encoder, seed: int = 0) -> Model:
    """Same head, freshly initialized backbone (Adebayo et al. 2018 model-randomization check).
    A map that survives this unchanged shows image structure, not what the model learned."""
    torch.manual_seed(seed)
    if isinstance(net_or_encoder, CLIPVisionModelWithProjection):
        rand = CLIPVisionModelWithProjection(net_or_encoder.config)
        return clip_model(rand, model.w, model.b, model.name + "_random")
    rand = resnet.build_model(pretrained=False)
    rand.fc.load_state_dict(net_or_encoder.fc.state_dict())
    return resnet_model(rand, model.name + "_random")


def to_input(images, model: Model) -> np.ndarray:
    """PIL images -> (N, 3, 224, 224) float32 model input."""
    return np.stack([model.transform(img).numpy() for img in images]).astype(np.float32)
