"""Loads and caches the pipelines. Only one model family is resident at a time."""

from __future__ import annotations

import gc
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .hardware import is_dgx_spark

log = logging.getLogger("webui")

DEVICE = "cuda"
DTYPE = torch.bfloat16
# Free memory needed to run LoRAs merged into the weights: a second copy of most weights (about 23 GB) and
# what generating needs on top of the model (about 25 GB).
MERGED_LORA_GB = 50


@dataclass(frozen=True)
class AvatarKey:
    version: str  # avatar-v1.0 | avatar-v1.5 | avatar-v1.6
    variant: str  # single | multi (only matters for v1.0, which has separate weights)
    use_distill: bool
    mix_steps: int
    mix_alpha: float
    lora_path: str
    lora_multiplier: float
    use_int8: bool


def torch_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@contextmanager
def _keep_default_dtype():
    """from_pretrained changes torch's default dtype while it runs; undo that if a load is cut short."""
    dtype = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(dtype)


def available_gb() -> float:
    """GPU memory that can still be allocated. The DGX Spark's is shared with the page cache, which is reclaimable."""
    if is_dgx_spark():
        import psutil

        return psutil.virtual_memory().available / 2**30
    return torch.cuda.mem_get_info()[0] / 2**30


def move_to_device(module: torch.nn.Module) -> torch.nn.Module:
    """``module.to(DEVICE)`` for weights that are memory-mapped from disk.

    On the DGX Spark, CUDA copies from a memory-mapped file about 50x slower than from ordinary memory,
    so each tensor is first copied out of the file.
    """
    if is_dgx_spark():
        with torch.no_grad():
            for t in [*module.parameters(), *module.buffers()]:
                if t.device.type == "cpu":
                    t.data = t.data.clone().to(DEVICE)
    return module.to(DEVICE)


def compile_blocks(dit: torch.nn.Module) -> None:
    """torch.compile each transformer block. The first pass with a new video size compiles, which takes longer."""
    if not configure_triton_ptxas():
        log.info("not compiling the model: Triton can't compile for this GPU")
        return
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 1024)
    dit.enable_sdpa()
    for block in dit.blocks:
        block.compile(fullgraph=False, dynamic=False,
                      options={"triton.cudagraphs": False, "epilogue_fusion": False,
                               "emulate_precision_casts": True})


class ModelManager:
    def __init__(self, base_ckpt: Path, avatar_ckpts: dict[str, Path], tmp_dir: Path):
        self.base_ckpt = Path(base_ckpt)
        self.avatar_ckpts = {k: Path(v) for k, v in avatar_ckpts.items()}
        self.tmp_dir = Path(tmp_dir)
        self.key: Any = None
        self.pipe = None
        self.vocal_separator = None
        self._shared = None  # (tokenizer, text encoder, VAE), the same for every model

    def describe(self) -> str | None:
        if self.key is None:
            return None
        if self.key == "base":
            return "LongCat-Video"
        k: AvatarKey = self.key
        s = k.version.replace("avatar-", "Avatar ")
        if k.version == "avatar-v1.0":
            s += f" ({k.variant})"
        if k.use_distill:
            s += f", distill mix {k.mix_steps}" if k.mix_steps else ", distill"
        if k.use_int8:
            s += ", int8"
        return s

    def unload(self, keep_shared: bool = False) -> None:
        """Free the model. ``keep_shared`` keeps the parts that the next model also uses."""
        if self.pipe is None and (keep_shared or self._shared is None):
            return
        if self.pipe is not None:
            log.info("unloading %s", self.describe())
        self.pipe = None
        self.vocal_separator = None
        self.key = None
        if not keep_shared:
            self._shared = None
        torch_gc()

    # -- shared text/vae components ------------------------------------------
    def _common(self):
        if self._shared is not None:
            return self._shared
        from transformers import AutoTokenizer, UMT5EncoderModel
        from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan

        ck = self.base_ckpt
        tokenizer = AutoTokenizer.from_pretrained(ck, subfolder="tokenizer", torch_dtype=DTYPE)
        text_encoder = move_to_device(UMT5EncoderModel.from_pretrained(
            ck, subfolder="text_encoder", torch_dtype=DTYPE, low_cpu_mem_usage=True))
        vae = move_to_device(AutoencoderKLWan.from_pretrained(ck, subfolder="vae", torch_dtype=DTYPE))
        if is_dgx_spark():
            vae.enable_conv2d()
        vae.enable_decoder_fused_padding()
        vae.enable_encoder_fused_padding()
        vae.enable_decoder_cache_views()
        vae.enable_encoder_cache_views()
        self._shared = tokenizer, text_encoder, vae
        return self._shared

    # -- base model ---------------------------------------------------------------
    def base(self):
        if self.key == "base":
            return self.pipe
        self.unload(keep_shared=True)
        with _keep_default_dtype():
            return self._load_base()

    def _load_base(self):
        from longcat_video.context_parallel import context_parallel_util
        from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
        from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
        from longcat_video.pipeline_longcat_video import LongCatVideoPipeline

        log.info("loading LongCat-Video from %s", self.base_ckpt)
        ck = self.base_ckpt
        tokenizer, text_encoder, vae = self._common()
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(ck, subfolder="scheduler", torch_dtype=DTYPE)
        dit = LongCatVideoTransformer3DModel.from_pretrained(
            ck, subfolder="dit", cp_split_hw=context_parallel_util.get_optimal_split(1), torch_dtype=DTYPE)
        pipe = LongCatVideoPipeline(tokenizer=tokenizer, text_encoder=text_encoder, vae=vae,
                                    scheduler=scheduler, dit=dit)
        move_to_device(dit)
        pipe.to(DEVICE)
        dit.merge_loras = available_gb() > MERGED_LORA_GB
        if dit.merge_loras:  # LoRAs that run as patched forwards stay eager
            compile_blocks(dit)
        pipe.dit.load_lora(str(ck / "lora" / "cfg_step_lora.safetensors"), "cfg_step_lora")
        pipe.dit.load_lora(str(ck / "lora" / "refinement_lora.safetensors"), "refinement_lora")
        self.pipe = pipe
        self.key = "base"
        return pipe

    # -- avatar model ---------------------------------------------------------------
    def avatar(self, key: AvatarKey):
        if self.key == key:
            return self.pipe, self.vocal_separator
        self.unload(keep_shared=True)
        with _keep_default_dtype():
            return self._load_avatar(key)

    def _load_avatar(self, key: AvatarKey):
        from audio_separator.separator import Separator
        from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
        from longcat_video.context_parallel import context_parallel_util
        from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
        from longcat_video.modules.quantization import load_quantized_dit
        from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
        from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline

        ck = self.avatar_ckpts[key.version]
        model_type = "avatar-v1.5" if key.version == "avatar-v1.6" else key.version
        cp_split_hw = context_parallel_util.get_optimal_split(1)
        log.info("loading %s from %s", key, ck)

        tokenizer, text_encoder, vae = self._common()
        if model_type == "avatar-v1.0":
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.base_ckpt, subfolder="scheduler",
                                                                        torch_dtype=DTYPE)
            subfolder = "avatar_single" if key.variant == "single" else "avatar_multi"
            dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(ck, subfolder=subfolder,
                                                                       cp_split_hw=cp_split_hw, torch_dtype=DTYPE)
            audio_model = ck / "chinese-wav2vec2-base"
        else:
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(ck, subfolder="scheduler", torch_dtype=DTYPE)
            if key.use_int8:
                dit = load_quantized_dit(str(ck), subfolder="base_model_int8", cp_split_hw=cp_split_hw)
            else:
                dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(ck, subfolder="base_model",
                                                                           cp_split_hw=cp_split_hw, torch_dtype=DTYPE)
            dit = move_to_device(dit)
            if key.use_distill:
                lora_kw = dict(lora_network_dim=128, lora_network_alpha=64)
                if key.mix_steps > 0:
                    paths = [ck / "loraA" / "lora.safetensors", ck / "loraB" / "lora.safetensors"]
                    missing = [str(p) for p in paths if not p.is_file()]
                    if missing:
                        raise FileNotFoundError(f"Mixing LoRA not found: {missing}")
                    dit.load_lora(str(paths[0]), "dmd", multiplier=1.0, **lora_kw)
                    dit.load_lora(str(paths[1]), "opsd", multiplier=1.0, **lora_kw)
                    # INT8 weights can't be merged into, and merging keeps a second copy of the weights
                    merge = not key.use_int8 and available_gb() > MERGED_LORA_GB
                    enable = dit.enable_merged_lora_mix if merge else dit.enable_lora_mix
                    enable("dmd", "opsd", key.mix_alpha, key.mix_steps)
                    if merge:
                        torch_gc()
                    else:
                        log.info("not merging the LoRAs: INT8 weights, or less than %d GB free", MERGED_LORA_GB)
                else:
                    lp = Path(key.lora_path)
                    lp = lp if lp.is_absolute() else ck / lp
                    if not lp.is_file():
                        raise FileNotFoundError(f"Distillation LoRA not found: {lp}")
                    dit.merge_lora(str(lp), lora_key="dmd", multiplier=key.lora_multiplier, **lora_kw)
            audio_model = ck / "whisper-large-v3"

        audio_encoder = move_to_device(get_audio_encoder(str(audio_model), model_type))
        audio_feature_extractor = get_audio_feature_extractor(str(audio_model), model_type)

        sep_dir = ck / "vocal_separator"
        separator = Separator(output_dir=self.tmp_dir / "vocals", output_single_stem="vocals",
                              model_file_dir=str(sep_dir))
        if separator.onnx_execution_provider == ["CUDAExecutionProvider"]:
            separator.onnx_execution_provider = [
                ("CUDAExecutionProvider", {"device_id": torch.cuda.current_device(),
                                           "cudnn_conv_algo_search": "HEURISTIC"})]
        separator.load_model("Kim_Vocal_2.onnx")

        pipe = LongCatVideoAvatarPipeline(tokenizer=tokenizer, text_encoder=text_encoder, vae=vae,
                                          scheduler=scheduler, dit=dit, audio_encoder=audio_encoder,
                                          audio_feature_extractor=audio_feature_extractor, model_type=model_type)
        move_to_device(dit)
        pipe.to(DEVICE)
        if not key.use_int8 and not dit.active_loras:  # like above
            compile_blocks(dit)
        self.pipe, self.vocal_separator, self.key = pipe, separator, key
        return pipe, separator


def avatar_checkpoint_problem(version: str, ck: Path) -> str | None:
    """Return why ``version`` can't load from ``ck``, or None if the files look present."""
    if not ck.is_dir():
        return f"{ck} not found"
    if version == "avatar-v1.0":
        need = ["avatar_single", "avatar_multi", "chinese-wav2vec2-base", "vocal_separator"]
    else:
        need = ["base_model", "scheduler", "whisper-large-v3", "vocal_separator"]
    missing = [n for n in need if not (ck / n).exists()]
    return f"missing {', '.join(missing)} in {ck}" if missing else None


def base_checkpoint_problem(ck: Path) -> str | None:
    if not ck.is_dir():
        return f"{ck} not found"
    missing = [n for n in ("dit", "vae", "text_encoder", "tokenizer", "scheduler", "lora") if not (ck / n).exists()]
    return f"missing {', '.join(missing)} in {ck}" if missing else None


def configure_triton_ptxas() -> bool:
    """Use the CUDA toolkit's ptxas when Triton's bundled one doesn't know this GPU.

    Returns whether Triton can compile for this GPU, which torch.compile needs too.
    The refinement LoRA runs block-sparse attention, a Triton kernel. Triton 3.5
    ships ptxas 12.8, which rejects newer GPUs such as the GB10 (sm_121a).
    """
    import shutil
    import subprocess

    if not torch.cuda.is_available():
        return False
    if os.environ.get("TRITON_PTXAS_PATH"):
        return True
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"

    def supports(ptxas: str) -> bool:
        try:
            out = subprocess.run([ptxas, "--help"], capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return arch in out

    try:
        import triton
        bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    except ImportError:
        return False
    if bundled.is_file() and supports(str(bundled)):
        return True
    candidates = [os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "ptxas"),
                  "/usr/local/cuda/bin/ptxas", shutil.which("ptxas") or ""]
    for c in candidates:
        if c and os.path.isfile(c) and supports(c):
            os.environ["TRITON_PTXAS_PATH"] = c
            log.info("Triton's bundled ptxas does not support %s; using %s", arch, c)
            return True
    log.warning("No ptxas supporting %s found; 720p refinement may fail and the models run uncompiled. Set TRITON_PTXAS_PATH.", arch)
    return False


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"name": None}
    free, total = torch.cuda.mem_get_info()
    return {"name": torch.cuda.get_device_name(), "free_gb": round(free / 2**30, 1),
            "total_gb": round(total / 2**30, 1),
            "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 1)}


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
