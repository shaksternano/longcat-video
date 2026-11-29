"""CPU tests for the faster paths: merged LoRAs, conv2d VAE convolutions, the KV cache across a LoRA switch."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan, WanCausalConv3d
from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel as AvatarDit
from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel as BaseDit
from longcat_video.modules.lora_utils import create_lora_network, merged_lora_weights
from webui import hardware, progress

PREFIX = "lora___lorahyphen___"


class Tiny(nn.Module):
    """Enough of a DiT for its LoRA methods."""

    _get_module_by_name = BaseDit._get_module_by_name
    _create_multi_lora_forward = BaseDit._create_multi_lora_forward
    enable_loras = BaseDit.enable_loras
    disable_all_loras = BaseDit.disable_all_loras
    enable_merged_lora = BaseDit.enable_merged_lora

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(6, 9)
        self.b = nn.Linear(9, 4)
        self.lora_dict, self.active_loras, self._unmerged_weights = {}, [], {}

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


class TinyMix(Tiny):
    enable_lora_mix = AvatarDit.enable_lora_mix
    enable_merged_lora_mix = AvatarDit.enable_merged_lora_mix
    set_lora_mix_step = AvatarDit.set_lora_mix_step
    disable_all_loras = AvatarDit.disable_all_loras
    enable_loras = AvatarDit.enable_loras

    def __init__(self):
        super().__init__()
        self.lora_mix_config = self._lora_mix_active = self._lora_mix_weights = None


def add_lora(model, key, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)
    a, b = PREFIX + "a", PREFIX + "b"
    state = {f"{a}.lora_down.weight": r(6, 6), **{f"{a}.lora_up.blocks.{i}.weight": r(3, 2) for i in range(3)},
             f"{a}.alpha_scale": torch.tensor(0.5),
             f"{b}.lora_down.weight": r(2, 9), f"{b}.lora_up.weight": r(4, 2), f"{b}.alpha_scale": torch.tensor(0.5)}
    net = create_lora_network(model, state, 1.0, 2, 1)
    net.load_state_dict(state, strict=True)
    model.lora_dict[key] = net


@pytest.mark.parametrize("multiplier", [1.0, 0.8])
def test_merged_lora_matches_runtime_and_restores(multiplier):
    m, x = Tiny(), torch.randn(5, 6)
    add_lora(m, "k", 1)
    m.lora_dict["k"].set_multiplier(multiplier)
    plain = m(x)
    m.enable_loras(["k"])
    runtime = m(x)
    m.disable_all_loras()
    weight = m.a.weight.clone()
    m.enable_merged_lora("k")
    assert torch.allclose(m(x), runtime, atol=1e-5) and not torch.allclose(m(x), plain, atol=1e-3)
    m.enable_merged_lora("k")  # enabling again must not merge twice
    assert torch.allclose(m(x), runtime, atol=1e-5)
    m.disable_all_loras()
    assert torch.equal(m.a.weight, weight) and torch.equal(m(x), plain)


@pytest.mark.parametrize("alpha", [1.0, 0.3])
def test_merged_mix_matches_runtime_mix(alpha):
    x, outs = torch.randn(5, 6), []
    torch.manual_seed(0)
    base = TinyMix().state_dict()
    for merged in (False, True):
        m = TinyMix()
        m.load_state_dict(base)
        add_lora(m, "dmd", 1)
        add_lora(m, "opsd", 2)
        (m.enable_merged_lora_mix if merged else m.enable_lora_mix)("dmd", "opsd", alpha, 4)
        assert m.set_lora_mix_step(0) is False and m.set_lora_mix_step(3) is False
        first = m(x)
        assert m.set_lora_mix_step(4) is True and m.set_lora_mix_step(5) is False
        second = m(x)
        assert m.set_lora_mix_step(0) is True
        assert torch.equal(m(x), first) and not torch.allclose(first, second, atol=1e-3)
        outs.append((first, second))
    for runtime, merged in zip(*outs):
        assert torch.allclose(runtime, merged, atol=1e-5)


def test_merge_rejects_non_linear():
    m = Tiny()
    add_lora(m, "k", 1)
    m.a = nn.Identity()
    with pytest.raises(TypeError):
        merged_lora_weights(m, [(m.lora_dict["k"], 1.0)])


@pytest.mark.parametrize("kernel,stride,padding", [
    (3, 1, 1), (1, 1, 0), ((3, 1, 1), 1, (1, 0, 0)), ((3, 1, 1), (2, 1, 1), 0), ((3, 1, 1), (2, 1, 1), (1, 0, 0))])
@pytest.mark.parametrize("fused", [False, True])
def test_conv2d_matches_conv3d(kernel, stride, padding, fused):
    conv = WanCausalConv3d(8, 6, kernel, stride, padding).double()
    conv.fuse_spatial_padding = fused
    x, cache = torch.randn(2, 8, 7, 12, 10).double(), torch.randn(2, 8, 2, 12, 10).double()
    want = conv(x), conv(x, cache)
    conv.use_conv2d = True
    for got, expected in zip((conv(x), conv(x, cache)), want):
        assert torch.allclose(got, expected, atol=1e-10)


def test_enable_conv2d_covers_the_whole_vae():
    vae = AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           latents_mean=[0.0] * 4, latents_std=[1.0] * 4)
    vae.enable_conv2d()
    assert all(m.use_conv2d for m in vae.modules() if isinstance(m, WanCausalConv3d))


def test_compiling_is_not_interrupted():
    frame = SimpleNamespace(f_code=SimpleNamespace(co_name="x", co_filename="/v/torch/_inductor/graph.py"), f_back=None)
    assert progress._unsafe_to_interrupt(frame)
    frame.f_code.co_filename = "/v/longcat_video/modules/blocks.py"
    assert not progress._unsafe_to_interrupt(frame)
    frame.f_code.co_name = "swap_lora_weights"
    assert progress._unsafe_to_interrupt(frame)


@pytest.mark.parametrize("gpu,product,expected", [
    ("NVIDIA GB10", "whatever", True), (None, "NVIDIA_DGX_Spark\n", True), ("NVIDIA GeForce RTX 4090", "X570", False),
    ("NVIDIA GeForce RTX 4090", None, False)])
def test_dgx_spark_detection(monkeypatch, tmp_path, gpu, product, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu is not None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: gpu)
    path = tmp_path / "product_name"
    if product is not None:
        path.write_text(product)
    monkeypatch.setattr(hardware, "DMI_PRODUCT", path)
    hardware.is_dgx_spark.cache_clear()
    try:
        assert hardware.is_dgx_spark() is expected
    finally:
        hardware.is_dgx_spark.cache_clear()
