"""probe.py - public pretrained image backbones: frozen features on Crop36 + linear probe (S-inference).

    python p1/probe.py --model dinov2
Pass: probe top-1 of the pretrained weights > the same architecture randomly initialised (chance).
Weights from timm ("timm:<name>") or Hugging Face ("hf:<repo>"); a model whose weights cannot be loaded is blocked.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, linear_probe, load_crops, seed_all  # noqa: E402

MODELS = {   # name: source            (phase)
    "dinov2": "timm:vit_small_patch14_dinov2.lvd142m",                 # P1 VFM
    "mae": "timm:vit_base_patch16_224.mae",                            # P1 VFM
    "ijepa": "hf:facebook/ijepa_vith14_1k",                            # P1 VFM
    "siglip2": "timm:vit_base_patch16_siglip_224.v2_webli",            # P1 VFM
    "beit": "hf:microsoft/beit-base-patch16-224-pt22k",                # P2 M03 (self-supervised only)
    "beitv2": "timm:beitv2_base_patch16_224.in1k_ft_in1k",             # P2 M03 (fine-tuned checkpoint)
    "data2vec": "hf:facebook/data2vec-vision-base",                    # P2 M03
    "msn": "hf:facebook/vit-msn-small",                                # P2 M03
    "mocov3": "mocov3url:https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/vit-b-300ep.pth.tar",                     # P2 M03 (MoCo v3 ViT-B, timm format on HF)
    "ibot": "none:no public iBOT weights in timm / transformers",      # P2 M03 -> needs the official repo
    "eva02": "timm:eva02_small_patch14_224.mim_in22k",                 # P2 M03 (MIM pre-training)
    "dinov3": "hf:facebook/dinov3-vits16-pretrain-lvd1689m",           # P2 M03 (gated: needs HF login)
}


def build(src, pretrained):
    kind, name = src.split(":", 1)
    if kind == "none":
        raise RuntimeError(name)
    if kind == "mocov3url":                                             # official MoCo v3 checkpoint
        import timm
        m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        if pretrained:
            sd = torch.hub.load_state_dict_from_url(name, map_location="cpu")["state_dict"]
            sd = {k.split("base_encoder.", 1)[1]: v for k, v in sd.items() if "module.base_encoder." in k}
            sd = {k: v for k, v in sd.items() if not k.startswith("head")}
            r = m.load_state_dict(sd, strict=False)
            assert len(r.missing_keys) <= 2, r.missing_keys[:5]
        return m, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), lambda o: o
    if kind == "hf-timm":
        kind, name = "timm", "hf-hub:" + name
    if kind == "timm":
        import timm
        m = timm.create_model(name, pretrained=pretrained, num_classes=0)
        cfg = m.pretrained_cfg
        size = cfg.get("input_size", (3, 224, 224))[-1]
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
        return m, size, mean, std, lambda o: o
    from transformers import AutoConfig, AutoImageProcessor, AutoModel
    if pretrained:
        m = AutoModel.from_pretrained(name)
    else:
        m = AutoModel.from_config(AutoConfig.from_pretrained(name))
    try:
        p = AutoImageProcessor.from_pretrained(name)
    except (OSError, ValueError):
        return m, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), lambda o: o.last_hidden_state.mean(1)
    size = p.size.get("height", p.size.get("shortest_edge", 224)) if isinstance(p.size, dict) else 224
    return m, size, p.image_mean, p.image_std, lambda o: o.last_hidden_state.mean(1)


@torch.no_grad()
def features(m, post, x, size, mean, std, dev, bs=256):
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), bs):
        b = F.interpolate((x[i:i + bs] + 1) / 2, size=size, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = m(pixel_values=(b - mean) / std) if not hasattr(m, "pretrained_cfg") else m((b - mean) / std)
        out.append(post(o).float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--n-train", type=int, default=10000)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, _ = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    idx = torch.randperm(len(xtr), device=dev)[: a.n_train]
    xtr, ytr = xtr[idx], ytr[idx]
    run = Run(f"probe_{a.model}", "VFM", "S-infer", 60)
    accs = {}
    try:
        for pre in (True, False):
            seed_all()
            m, size, mean, std, post = build(MODELS[a.model], pre)
            m = m.to(dev).eval()
            ftr = features(m, post, xtr, size, mean, std, dev)
            fte = features(m, post, xte, size, mean, std, dev)
            accs[pre] = linear_probe(ftr, ytr, fte, yte)
            del m
            torch.cuda.empty_cache()
    except Exception as e:
        return run.finish("blocked", f"weights / package: {type(e).__name__}: {str(e).splitlines()[0][:140]}",
                          notes=MODELS[a.model])
    ok = accs[True] > accs[False]
    run.finish("pass" if ok else "fail", "pretrained features beat random init" if ok else
               "pretrained not better than random init", "probe top1", accs[True], accs[False],
               f"{MODELS[a.model]}; frozen features, mean-pooled; {len(xtr)} train crops")


if __name__ == "__main__":
    main()
