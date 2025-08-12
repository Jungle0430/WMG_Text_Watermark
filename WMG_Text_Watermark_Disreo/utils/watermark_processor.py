import ast
import types
import torch
import random
import numpy as np
from dataclasses import dataclass, field
from torch import FloatTensor, LongTensor
from transformers import LogitsProcessor, LogitsProcessorList, GenerationMixin, GenerationConfig

from utils.psi import Psi_Reorganize
from utils.base import AbstractReorganize, AbstractContextCodeExtractor, AbstractScore

@dataclass
class All_ContextCodeExtractor(AbstractContextCodeExtractor):
    def extract(self, context: LongTensor) -> any:
        return np.array(context).tobytes()


@dataclass
class PrevN_ContextCodeExtractor(AbstractContextCodeExtractor):
    """Extracts the last n tokens in the context"""

    n: int

    def extract(self, context: LongTensor) -> any:
        return np.array(context[-self.n :]).tobytes()
    
def patch_model(model: GenerationMixin):
    original_generate = model.generate
    original__get_logits_warper = model._get_logits_warper

    context = {}

    def generate(self, *args, logits_warper=None, **kargs):
        logits_warper = (
            logits_warper if logits_warper is not None else LogitsProcessorList()
        )
        context["logits_warper"] = logits_warper
        return original_generate(*args, **kargs)

    def _get_logits_warper(self, *args, **kargs):
        warpers = original__get_logits_warper(*args, **kargs)
        if "logits_warper" in context:
            warpers = self._merge_criteria_processor_list(
                warpers, context["logits_warper"]
            )
        return warpers

    def _clear_patch_context(self):
        context.clear()

    model.generate = types.MethodType(generate, model)
    model._get_logits_warper = types.MethodType(_get_logits_warper, model)
    model._clear_patch_context = types.MethodType(_clear_patch_context, model)


class WatermarkLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        watermark: str,
        watermark_len: int,
        vocab_size: int,
        psi: float = 0.5,
        phi: float = 0.5,
        context_width: int = 5,
        device: torch.device = torch.device("cpu" if not torch.cuda.is_available() else "cuda"),
        private_key: str = "default_private_key",
    ):
        self.reorganize = Psi_Reorganize(psi=psi)
        self.watermark = watermark
        self.watermark_len = watermark_len
        
        # 处理watermark长度：过长则截断，过短则补0
        if len(self.watermark) > self.watermark_len:
            self.watermark = self.watermark[:self.watermark_len]
        elif len(self.watermark) < self.watermark_len:
            self.watermark += "0" * (self.watermark_len - len(self.watermark))
        
        self.vocab_size = vocab_size
        self.context_width = context_width
        self.context_code_extractor = PrevN_ContextCodeExtractor(self.context_width)
        self.device = device
        self.private_key = private_key.encode("utf-8")
        
        self.shuffle_code = None
        self.current_watermark = None
        self.rng = torch.Generator(device=self.device)

    def get_rng_seed(self, context_code: any) -> any:
        import hashlib

        m = hashlib.sha256()
        m.update(context_code)
        m.update(self.private_key)
        full_hash = m.digest()
        seed = int.from_bytes(full_hash, "big") % (2 ** 32 - 1)
        return seed

    def _update_seed_and_pos(self, input_ids):
        context_code = self.context_code_extractor.extract(input_ids[-self.context_width:])
        seed = self.get_rng_seed(context_code)
        self.rng.manual_seed(seed)
        
        random.seed(seed)
        pos = random.randint(0,  self.watermark_len - 1)
        self.current_watermark = self.watermark[pos]
        # print(f"seed: {seed}, pos: {pos}")

    def _update_shuffled_code(self):
        self.shuffle_code = self.reorganize.shuffle_code_type.from_random(self.rng, self.vocab_size)

    def __call__(self, input_ids: LongTensor, scores: FloatTensor) -> FloatTensor:
        self._update_seed_and_pos(input_ids)
        self._update_shuffled_code()
        
        reorganized_scores = self.reorganize.reorganize_logits(self.shuffle_code.shuffle, scores, int(self.current_watermark))
        # print(f"self.shuffle_code.shuffle: {self.shuffle_code.shuffle}")
        return reorganized_scores
    
class WatermarkExtractor:
    def __init__(
        self,
        vocab_size: int,
        context_width: int,
        watermark_len: int,
        psi: float = 0.5,
        phi: float = 0.5,
        private_key: str = "default_private_key",
        device: torch.device = torch.device("cpu" if not torch.cuda.is_available() else "cuda")
    ):
        self.reorganize = Psi_Reorganize(psi=psi)
        self.vocab_size = vocab_size
        self.context_width = context_width
        self.watermark_len = watermark_len
        self.context_code_extractor = PrevN_ContextCodeExtractor(self.context_width)
        self.phi = phi
        self.private_key = private_key.encode("utf-8")
        self.device = device
        self.shuffle_code = None
        self.rng = torch.Generator(device=self.device)
        self.pos = 0
        
    def get_rng_seed(self, context_code: any) -> any:
        import hashlib

        m = hashlib.sha256()
        m.update(context_code)
        m.update(self.private_key)
        full_hash = m.digest()
        seed = int.from_bytes(full_hash, "big") % (2 ** 32 - 1)
        return seed

    def _update_seed_and_pos(self, input_ids):
        context_code = self.context_code_extractor.extract(input_ids[-self.context_width:])
        seed = self.get_rng_seed(context_code)
        self.rng.manual_seed(seed)
        
        random.seed(seed)
        self.pos = random.randint(0,  self.watermark_len - 1)
        # print(f"seed: {seed}, self.pos: {self.pos}")

    def _update_shuffled_code(self):
        self.shuffle_code = self.reorganize.shuffle_code_type.from_random(self.rng, self.vocab_size)

    def extract(self, output_tokens: LongTensor, prompt_len: int = 0) -> str:
        watermark_count = [0] * self.watermark_len
        for idx in range(prompt_len, len(output_tokens)):
            self._update_seed_and_pos(output_tokens[:idx])
            self._update_shuffled_code()
            position = torch.nonzero(torch.eq(self.shuffle_code.shuffle.squeeze(0), output_tokens[idx]), as_tuple=True)[0]
            # print(f"self.shuffle_code.shuffle: {self.shuffle_code.shuffle.squeeze(0)}")
            
            if position >= self.vocab_size * (1 - self.phi):
                watermark_count[self.pos] += 1
            elif position <= self.vocab_size * self.phi:
                watermark_count[self.pos] -= 1

        return "".join("0" if watermark_count[i] < 0 else "1" for i in range(self.watermark_len))