import json
import torch
import random
import numpy as np
from typing import Any, Mapping
from abc import ABC, abstractmethod
from torch import FloatTensor, LongTensor
from torch.nn import functional as F

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ValueError("Boolean value expected.")
    
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def convert_tensor_to_list(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().tolist()
    elif isinstance(obj, list):
        return [convert_tensor_to_list(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_tensor_to_list(value) for key, value in obj.items()}
    else:
        return obj
    
def write_jsonlines(data, file_path):
    with open(file_path, 'w') as fp:
        for obj in data:
            converted_obj = convert_tensor_to_list(obj)
            fp.write(json.dumps(converted_obj) + '\n')

def write_json(obj: Mapping[str, Any], filename: str, indent: int = None):
    if 'private_key' in obj and isinstance(obj['private_key'], bytes):
        obj['private_key'] = obj['private_key'].decode("utf-8")
        
    if 'message_ints' in obj:
        del obj['message_ints']
        
    if 'key_stream' in obj:
        del obj['key_stream']
        
    with open(filename, "w") as fp:
        json.dump(obj, fp, indent=indent)

class AbstractShuffleCode(ABC):
    @classmethod
    @abstractmethod
    def from_random(
        cls,
        #  rng: Union[torch.Generator, list[torch.Generator]],
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ):
        """When rng is a list, it should have the same length as the batch size."""
        pass


class AbstractReorganize(ABC):
    watermark_code_type: type[AbstractShuffleCode]

    @abstractmethod
    def reorganize_logits(
        self, code: AbstractShuffleCode, p_logits: FloatTensor
    ) -> FloatTensor:
        pass


class AbstractScore(ABC):
    @abstractmethod
    def score(self, p_logits: FloatTensor, q_logits: FloatTensor) -> FloatTensor:
        """p is the original distribution, q is the distribution after reorganizing."""
        pass


class LLR_Score(AbstractScore):
    def score(self, p_logits: FloatTensor, q_logits: FloatTensor) -> FloatTensor:
        return F.log_softmax(q_logits, dim=-1) - F.log_softmax(p_logits, dim=-1)


class AbstractContextCodeExtractor(ABC):
    @abstractmethod
    def extract(self, context: LongTensor) -> any:
        """Should return a context code `c` which will be used to initialize a torch.Generator."""
        pass