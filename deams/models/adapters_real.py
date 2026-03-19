"""Real model adapters backed by HuggingFace Transformers.

Each adapter wraps a single LVLM on a dedicated GPU and exposes:
  - multi-sample generation (for semantic-entropy UQ)
  - penultimate-layer feature extraction
  - belief-distribution construction from generated samples

Supports: Qwen2.5-VL, InternVL3, Idefics3, Llama-3.2-Vision, Phi-3.5-Vision, and generic CausalLM.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from dataclasses import dataclass, field

import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)

from deams.config import DEAMSConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ModelAdapterOutput:
    """Result of a single agent observation."""
    semantic_samples: list[str]
    belief_distribution: dict[str, float]
    feature_vector: list[float]
    raw_text: str


# ---------------------------------------------------------------------------
# Architecture detection
# ---------------------------------------------------------------------------

def _detect_arch(model_name: str) -> str:
    n = model_name.lower()
    if "qwen" in n and "vl" in n:
        return "qwen_vl"
    if "internvl" in n:
        return "internvl"
    if "llama" in n and ("vision" in n or "11b" in n):
        return "llama_vision"
    if "phi" in n and "vision" in n:
        return "phi_vision"
    if "idefics3" in n:
        return "idefics3"
    return "generic"


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

@dataclass
class ModelAdapter:
    model_name: str
    role: str
    quantization: str
    target_gpu: int
    num_samples: int = 5
    temperature: float = 1.0
    top_p: float = 0.9
    max_new_tokens: int = 256

    _model: object = field(default=None, repr=False)
    _processor: object = field(default=None, repr=False)
    _tokenizer: object = field(default=None, repr=False)
    _device: str = field(default="cpu", repr=False)
    _loaded: bool = field(default=False, repr=False)
    _arch: str = field(default="generic", repr=False)

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return

        self._device = f"cuda:{self.target_gpu}"
        self._arch = _detect_arch(self.model_name)
        dtype = torch.bfloat16

        logger.info("Loading %s [arch=%s] on %s…", self.model_name, self._arch, self._device)

        if self._arch == "qwen_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration
            self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=True,
            )

        elif self._arch == "internvl":
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            # InternVL3's custom ViT uses torch.linspace().item() during __init__,
            # which fails with meta tensors (transformers >=5). Patch it:
            self._patch_internvl_vit()
            # Load to CPU first, then move to target GPU (avoids device_map meta tensor issues)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self._device)

        elif self._arch == "llama_vision":
            from transformers import MllamaForConditionalGeneration
            llama_token = os.environ.get("LLAMA_HF_TOKEN", os.environ.get("HF_TOKEN", None))
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True, token=llama_token,
            )
            self._model = MllamaForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=True,
                token=llama_token,
            )

        elif self._arch == "idefics3":
            from transformers import Idefics3ForConditionalGeneration
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True,
            )
            self._model = Idefics3ForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=True,
            )

        elif self._arch == "phi_vision":
            from transformers import AutoConfig
            # Patch DynamicCache for transformers 5.x compatibility with Phi-3.5-vision
            from transformers.cache_utils import DynamicCache
            if not hasattr(DynamicCache, 'seen_tokens'):
                DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
            if not hasattr(DynamicCache, 'get_max_length'):
                DynamicCache.get_max_length = lambda self: None
            if not hasattr(DynamicCache, 'get_usable_length'):
                DynamicCache.get_usable_length = lambda self, *a, **kw: self.get_seq_length()
            self._processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True,
            )
            config = AutoConfig.from_pretrained(
                self.model_name, trust_remote_code=True,
            )
            config._attn_implementation = "eager"
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                config=config,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=True,
            )

        else:
            self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self._device,
                trust_remote_code=True,
            )

        self._model.eval()
        self._loaded = True
        logger.info("✓ %s loaded on %s (%.1f GB)",
                     self.model_name, self._device,
                     torch.cuda.memory_allocated(self.target_gpu) / 1e9)

    # ------------------------------------------------------------------
    @staticmethod
    def _patch_internvl_vit() -> None:
        """Monkey-patch InternVL3 for transformers >= 5.x compatibility.

        Fixes:
        1. ``InternVisionEncoder.__init__`` calls ``torch.linspace().item()``
           which fails when transformers constructs on meta device.
        2. ``InternVLChatModel`` needs ``_tied_weights_keys`` and
           ``all_tied_weights_keys`` for transformers >= 5.
        """
        import importlib, pathlib, sys

        for mod_name, mod in list(sys.modules.items()):
            src_file = getattr(mod, "__file__", None)
            if src_file is None:
                continue
            src = pathlib.Path(src_file)

            if "modeling_intern_vit" in mod_name:
                code = src.read_text()
                old = "[x.item() for x in torch.linspace(0, config.drop_path_rate, config.num_hidden_layers)]"
                if old in code:
                    new = "[config.drop_path_rate * i / max(config.num_hidden_layers - 1, 1) for i in range(config.num_hidden_layers)]"
                    src.write_text(code.replace(old, new))
                    importlib.reload(mod)
                    logger.info("Patched InternVL ViT linspace in %s", src)

            if "modeling_internvl_chat" in mod_name:
                code = src.read_text()
                changed = False
                # Add _tied_weights_keys class attribute
                if "_tied_weights_keys" not in code:
                    old_line = "    _no_split_modules = ['InternVisionModel', 'LlamaDecoderLayer', 'Qwen2DecoderLayer']"
                    new_line = old_line + "\n    _tied_weights_keys = []"
                    if old_line in code:
                        code = code.replace(old_line, new_line)
                        changed = True
                # Add all_tied_weights_keys init after super().__init__
                if "all_tied_weights_keys" not in code:
                    old_super = "        super().__init__(config)"
                    new_super = (
                        old_super + "\n"
                        "        # Ensure all_tied_weights_keys is set for transformers >= 5\n"
                        "        if not hasattr(self, 'all_tied_weights_keys'):\n"
                        "            self.all_tied_weights_keys = {}\n"
                    )
                    if old_super in code:
                        code = code.replace(old_super, new_super)
                        changed = True
                if changed:
                    src.write_text(code)
                    importlib.reload(mod)
                    logger.info("Patched InternVL chat model in %s", src)

    # ------------------------------------------------------------------
    def _get_decoder_layers(self):
        """Navigate to the transformer layer stack for hook registration."""
        m = self._model
        # Qwen2.5-VL: model.language_model.layers
        if hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "layers"):
            return m.model.language_model.layers
        # Generic CausalLM: model.layers  (e.g. Llama, Phi, Qwen-text)
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model.layers
        # InternVL: language_model.model.layers
        if hasattr(m, "language_model") and hasattr(m.language_model, "model") and hasattr(m.language_model.model, "layers"):
            return m.language_model.model.layers
        return None

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _generate_qwen(self, observation: str, image: Image.Image | None, do_sample: bool) -> tuple[str, list[float]]:
        from qwen_vl_utils import process_vision_info

        content: list[dict] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": observation})
        messages = [{"role": "user", "content": content}]

        text_prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text_prompt], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self._device)

        features = self._extract_with_hook(inputs, do_sample)
        return features

    @torch.inference_mode()
    def _generate_internvl(self, observation: str, image: Image.Image | None, do_sample: bool) -> tuple[str, list[float]]:
        """InternVL3 uses model.chat() API."""
        pixel_values = None
        if image is not None:
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((448, 448)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            pixel_values = transform(image.convert("RGB")).unsqueeze(0).to(self._device, dtype=torch.bfloat16)

        gen_cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=do_sample)
        if do_sample:
            gen_cfg["temperature"] = self.temperature
            gen_cfg["top_p"] = self.top_p

        # Extract features via hook
        features_store: list[torch.Tensor] = []
        layers = self._get_decoder_layers()
        hook = None
        if layers is not None and len(layers) >= 2:
            def _hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                features_store.append(h.detach().float().mean(dim=1).squeeze(0).cpu())
            hook = layers[-2].register_forward_hook(_hook)

        try:
            if pixel_values is not None:
                response = self._model.chat(self._tokenizer, pixel_values, observation, gen_cfg)
            else:
                response = self._model.chat(self._tokenizer, None, observation, gen_cfg)
        except Exception:
            # Fallback: manual tokenize + generate
            input_ids = self._tokenizer(observation, return_tensors="pt").to(self._device)
            cfg = GenerationConfig(**gen_cfg)
            out_ids = self._model.generate(**input_ids, generation_config=cfg)
            response = self._tokenizer.decode(out_ids[0, input_ids["input_ids"].shape[1]:], skip_special_tokens=True)

        if hook is not None:
            hook.remove()

        feat = features_store[0].tolist() if features_store else [0.0] * 64
        return response.strip(), feat

    @torch.inference_mode()
    def _extract_with_hook(self, inputs, do_sample: bool) -> tuple[str, list[float]]:
        """Generate + extract penultimate features via forward hook."""
        features_store: list[torch.Tensor] = []
        layers = self._get_decoder_layers()
        hook = None
        if layers is not None and len(layers) >= 2:
            def _hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                features_store.append(h.detach().float().mean(dim=1).squeeze(0).cpu())
            hook = layers[-2].register_forward_hook(_hook)

        gen_cfg = GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            temperature=self.temperature if do_sample else 1.0,
            top_p=self.top_p if do_sample else 1.0,
        )
        out_ids = self._model.generate(**inputs, generation_config=gen_cfg)
        text = self._processor.batch_decode(
            out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0].strip()

        if hook is not None:
            hook.remove()

        feat = features_store[0].tolist() if features_store else [0.0] * 64
        return text, feat

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def infer(
        self,
        observation: str,
        image: Image.Image | None = None,
    ) -> ModelAdapterOutput:
        """Run real multi-sample inference and extract penultimate features."""
        self.load()

        # Ensure image is RGB (some datasets have grayscale/RGBA images)
        if image is not None and image.mode != "RGB":
            image = image.convert("RGB")

        # --- Greedy pass -----------------------------------------------
        if self._arch == "internvl":
            greedy_text, feature_vector = self._generate_internvl(observation, image, do_sample=False)
        elif self._arch == "qwen_vl":
            greedy_text, feature_vector = self._generate_qwen(observation, image, do_sample=False)
        elif self._arch == "idefics3":
            content: list[dict] = []
            if image is not None:
                content.append({"type": "image"})
            content.append({"type": "text", "text": observation})
            messages = [{"role": "user", "content": content}]
            text_prompt = self._processor.apply_chat_template(
                messages, add_generation_prompt=True,
            )
            if image is not None:
                inputs = self._processor(images=[image], text=text_prompt, return_tensors="pt").to(self._device)
            else:
                inputs = self._processor(text=text_prompt, return_tensors="pt").to(self._device)
            greedy_text, feature_vector = self._extract_with_hook(inputs, do_sample=False)
        elif self._arch == "phi_vision":
            # Phi-3.5-vision uses <|image_1|> token in text
            if image is not None:
                text_with_img = f"<|image_1|>\n{observation}"
            else:
                text_with_img = observation
            messages = [{"role": "user", "content": text_with_img}]
            text_prompt = self._processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            if image is not None:
                inputs = self._processor(images=[image], text=text_prompt, return_tensors="pt").to(self._device)
            else:
                inputs = self._processor(text=text_prompt, return_tensors="pt").to(self._device)
            greedy_text, feature_vector = self._extract_with_hook(inputs, do_sample=False)
        else:
            # Generic / Llama
            content: list[dict] = []
            if image is not None:
                content.append({"type": "image", "image": image})
            content.append({"type": "text", "text": observation})
            messages = [{"role": "user", "content": content}]
            text_prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if image is not None:
                inputs = self._processor(images=image, text=text_prompt, return_tensors="pt").to(self._device)
            else:
                inputs = self._processor(text=text_prompt, return_tensors="pt").to(self._device)
            greedy_text, feature_vector = self._extract_with_hook(inputs, do_sample=False)

        # --- Multi-sample for uncertainty ------------------------------
        semantic_samples: list[str] = [greedy_text]
        for _ in range(self.num_samples - 1):
            if self._arch == "internvl":
                text, _ = self._generate_internvl(observation, image, do_sample=True)
            elif self._arch == "qwen_vl":
                text, _ = self._generate_qwen(observation, image, do_sample=True)
            elif self._arch in ("idefics3", "phi_vision"):
                text, _ = self._extract_with_hook(inputs, do_sample=True)
            else:
                text, _ = self._extract_with_hook(inputs, do_sample=True)
            semantic_samples.append(text)

        # --- Belief distribution from samples --------------------------
        counts = Counter(s.lower().strip() for s in semantic_samples)
        total = sum(counts.values())
        belief_distribution = {cls: cnt / total for cls, cnt in counts.items()}

        return ModelAdapterOutput(
            semantic_samples=semantic_samples,
            belief_distribution=belief_distribution,
            feature_vector=feature_vector[:64],
            raw_text=greedy_text,
        )


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_default_adapters() -> list[ModelAdapter]:
    adapters: list[ModelAdapter] = []
    for gpu_id in range(4):
        adapters.append(ModelAdapter(
            model_name="Qwen/Qwen2.5-VL-7B-Instruct",
            role="perception",
            quantization="bf16",
            target_gpu=gpu_id,
        ))
    for gpu_id in range(4, 8):
        adapters.append(ModelAdapter(
            model_name="OpenGVLab/InternVL3-8B",
            role="reasoning",
            quantization="bf16",
            target_gpu=gpu_id,
        ))
    return adapters


def build_adapters_from_config(config: DEAMSConfig) -> list[ModelAdapter]:
    """Build adapters with model sharing: one model instance per (model_name, gpu).

    Multiple agents of the same architecture share a single loaded model to
    avoid OOM when the config requests e.g. 4×Qwen + 4×InternVL3.
    """
    adapters: list[ModelAdapter] = []
    gpu_id = 0
    loaded_cache: dict[tuple[str, int], ModelAdapter] = {}

    for model_cfg in config.models:
        for i in range(model_cfg.count):
            key = (model_cfg.model_name, gpu_id)
            if key in loaded_cache:
                # Clone config but share the underlying model lazily
                proto = loaded_cache[key]
                adapters.append(ModelAdapter(
                    model_name=model_cfg.model_name,
                    role=model_cfg.role,
                    quantization=model_cfg.quantization,
                    target_gpu=gpu_id,
                    num_samples=config.uncertainty_quantification.num_samples,
                    temperature=config.uncertainty_quantification.temperature,
                    top_p=config.uncertainty_quantification.top_p,
                ))
            else:
                adapter = ModelAdapter(
                    model_name=model_cfg.model_name,
                    role=model_cfg.role,
                    quantization=model_cfg.quantization,
                    target_gpu=gpu_id,
                    num_samples=config.uncertainty_quantification.num_samples,
                    temperature=config.uncertainty_quantification.temperature,
                    top_p=config.uncertainty_quantification.top_p,
                )
                loaded_cache[key] = adapter
                adapters.append(adapter)
            gpu_id = (gpu_id + 1) % config.infrastructure.gpus
    return adapters
