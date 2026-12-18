"""One exportable network for the whole on-device pipeline.

    normalised log-mel (1,1,128,T) --frozen MobileNetV3--> maps at the tapped layers + final map
         ├─ tag head      -> tag_probs   (1, K)      sigmoid; includes Speech (the VAD gate)
         ├─ speaker branch-> spk_emb     (1, 192)    (L2-normalise + cluster outside the graph)
         └─ overlap head  -> overlap_prob(1, T25)    one value per 40 ms frame of the window (optional)

The mel front end is NOT part of the graph (see mel_reference.py): torch.stft has no TFLite / NNAPI equivalent and
a hand-written mel on the phone is cheap. Input = exactly what `Backbone.mel(wave)` produces, shape (1,1,128,T).
"""
from typing import Optional

import torch
import torch.nn as nn

from ..common.backbone import Backbone
from ..speaker.model import SpeakerBranch
from ..speaker.overlap_model import OverlapHead
from ..tags.evaluate import load_tag_model


class JointNet(nn.Module):
    def __init__(self, backbone: Backbone, tag_head: nn.Module, spk: SpeakerBranch, ov: Optional[OverlapHead] = None):
        super().__init__()
        self.features, self.tag_head, self.spk, self.ov = backbone.features, tag_head, spk, ov
        self.spk_taps = list(spk.tap_ids)
        self.ov_taps = list(ov.tap_ids) if ov is not None else []
        self.want = set(self.spk_taps) | set(self.ov_taps)

    def forward(self, mel: torch.Tensor):                       # mel: (B,1,n_mels,T)
        x, maps = mel, {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.want:
                maps[i] = x
        tag = torch.sigmoid(self.tag_head(x)[0])
        emb = self.spk(mel.squeeze(1), maps)
        if self.ov is None:
            return tag, emb
        return tag, emb, torch.sigmoid(self.ov(maps))


def load_joint(tag_ckpt: str, spk_ckpt: str, overlap_ckpt: Optional[str] = None) -> JointNet:
    tm = load_tag_model(tag_ckpt, "cpu")
    sk = torch.load(spk_ckpt, map_location="cpu")
    M = sk["model"]
    assert M["backbone"] == tm.backbone.name, "tag and speaker models must share the same backbone"
    spk = SpeakerBranch({int(k): v for k, v in sk["tap_dims"].items()}, M["n_mels"], M["c"], M["tap_c"], M["emb"])
    spk.load_state_dict(sk["branch"])
    ov = None
    if overlap_ckpt:
        ok = torch.load(overlap_ckpt, map_location="cpu")
        assert ok["model"]["backbone"] == tm.backbone.name
        ov = OverlapHead({int(k): v for k, v in ok["tap_dims"].items()}, ok["model"]["c"])
        ov.load_state_dict(ok["head"])
    net = JointNet(tm.backbone, tm.head, spk, ov).eval()
    net.backbone = tm.backbone            # keep the mel front end reachable for tests (not part of forward)
    net.class_names, net.tag_thresholds = tm.class_names, tm.thresholds
    ck = torch.load(tag_ckpt, map_location="cpu")
    net.class_groups = [c.get("group", "") for c in ck["classes"]]
    return net


class AlwaysOnNet(nn.Module):
    """Graph A (runs on EVERY window): backbone + tag head (+ overlap head). Also emits the backbone feature maps the
    speaker branch needs, so graph B never has to re-run the backbone."""

    def __init__(self, joint: JointNet):
        super().__init__()
        self.features, self.tag_head, self.ov = joint.features, joint.tag_head, joint.ov
        self.spk_taps, self.want = joint.spk_taps, joint.want

    def forward(self, mel):
        x, maps = mel, {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.want:
                maps[i] = x
        out = [torch.sigmoid(self.tag_head(x)[0])]
        if self.ov is not None:
            out.append(torch.sigmoid(self.ov(maps)))
        return (*out, *[maps[i] for i in self.spk_taps])


class SpeakerNet(nn.Module):
    """Graph B (runs ONLY when the Speech gate fires): (mel, tapped maps) -> embedding."""

    def __init__(self, joint: JointNet):
        super().__init__()
        self.spk, self.spk_taps = joint.spk, joint.spk_taps

    def forward(self, mel, *maps):
        return self.spk(mel.squeeze(1), dict(zip(self.spk_taps, maps)))


def split(joint: JointNet):
    return AlwaysOnNet(joint).eval(), SpeakerNet(joint).eval()


class TagsNet(nn.Module):
    """Tags-only graph: normalised log-mel (B,1,128,T) -> tag_probs (B,K). Backbone runs through the final layer only."""

    def __init__(self, backbone: Backbone, tag_head: nn.Module):
        super().__init__()
        self.features, self.tag_head = backbone.features, tag_head

    def forward(self, mel):
        x = mel
        for layer in self.features:
            x = layer(x)
        return torch.sigmoid(self.tag_head(x)[0])


def load_tags_net(tag_ckpt: str) -> TagsNet:
    tm = load_tag_model(tag_ckpt, "cpu")
    net = TagsNet(tm.backbone, tm.head).eval()
    net.backbone = tm.backbone
    net.class_names, net.tag_thresholds = tm.class_names, tm.thresholds
    ck = torch.load(tag_ckpt, map_location="cpu")
    net.class_groups = [c.get("group", "") for c in ck["classes"]]
    return net
