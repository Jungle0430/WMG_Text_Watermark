import torch
from torch import FloatTensor, LongTensor
from dataclasses import dataclass
from torch.nn import functional as F

# utils.
from utils.base import AbstractShuffleCode, AbstractReorganize, AbstractContextCodeExtractor

@dataclass
class All_ContextCodeExtractor(AbstractContextCodeExtractor):
    def extract(self, context: LongTensor) -> any:
        return context.detach().cpu().numpy().tobytes()


@dataclass
class PrevN_ContextCodeExtractor(AbstractContextCodeExtractor):
    """Extracts the last n tokens in the context"""

    n: int

    def extract(self, context: LongTensor) -> any:
        return context[-self.n :].detach().cpu().numpy().tobytes()


class Psi_ShuffleCode(AbstractShuffleCode):
    def __init__(self, shuffle: LongTensor):
        self.shuffle = shuffle
        self.unshuffle = torch.argsort(shuffle, dim=-1)

    @classmethod
    def from_random(
        cls,
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ):
        if isinstance(rng, list):
            batch_size = len(rng)
            shuffle = torch.stack(
                [
                    torch.randperm(vocab_size, generator=rng[i], device=rng[i].device)
                    for i in range(batch_size)
                ]
            )
        else:
            shuffle = torch.randperm(vocab_size, generator=rng, device=rng.device)
        return cls(shuffle)


class Psi_Reorganize(AbstractReorganize):
    shuffle_code_type = Psi_ShuffleCode

    def __init__(self, psi: float = 0.5):
        assert 0 <= psi <= 0.5
        print(f"Psi_Reorganize: psi={psi}")
        self.psi = psi

    def __repr__(self):
        return f"Psi_Reorganize(psi={self.psi})"

    def reorganize_logits(
        self,
        shuffle_code: LongTensor,
        p_logits: FloatTensor,
        message: int = 0,
        use_bias: bool = True,
        topk: int = 8
    ) -> FloatTensor:
        # s_p_logits = torch.gather(p_logits, -1, shuffle_code.shuffle)
        s_p_logits = torch.gather(p_logits, -1, shuffle_code)
        if message == 0:
            s_p_logits = torch.flip(s_p_logits, dims=[-1])
        
        if use_bias:
            topk_values, _ = torch.topk(p_logits, k=topk, dim=-1)
            topk_probs = torch.softmax(topk_values, dim=-1)
            topk_entropy = -torch.sum(topk_probs * torch.log(topk_probs + 1e-10), dim=-1)
            normalized_entropy = (topk_entropy / torch.log(torch.tensor(topk))).item()
            feedback_bias = normalized_entropy * torch.mean(topk_values, dim=-1).item()
            half_idx = s_p_logits.size(-1) // 2
            s_p_logits[..., half_idx:] += feedback_bias
        
        s_log_cumsum = torch.logcumsumexp(s_p_logits, dim=-1)
        s_log_cumsum = s_log_cumsum - s_log_cumsum[..., -1:]
        s_cumsum = torch.exp(s_log_cumsum)
        s_p = F.softmax(s_p_logits, dim=-1)

        #  _t = torch.cat([torch.zeros_like(s_cumsum[..., :1]), s_cumsum], dim=-1)
        boundary_1 = torch.argmax((s_cumsum > self.psi).to(torch.int), dim=-1, keepdim=True)
        p_boundary_1 = torch.gather(s_p, -1, boundary_1)
        portion_in_right_1 = (torch.gather(s_cumsum, -1, boundary_1) - self.psi) / p_boundary_1
        portion_in_right_1 = torch.clamp(portion_in_right_1, 0, 1)
        s_all_portion_in_right_1 = (s_cumsum > self.psi).type_as(p_logits)
        s_all_portion_in_right_1.scatter_(-1, boundary_1, portion_in_right_1)

        boundary_2 = torch.argmax((s_cumsum > (1-self.psi)).to(torch.int), dim=-1, keepdim=True)
        p_boundary_2 = torch.gather(s_p, -1, boundary_2)
        portion_in_right_2 = (torch.gather(s_cumsum, -1, boundary_2) - (1-self.psi)) / p_boundary_2
        portion_in_right_2 = torch.clamp(portion_in_right_2, 0, 1)
        s_all_portion_in_right_2 = (s_cumsum > (1-self.psi)).type_as(p_logits)
        s_all_portion_in_right_2.scatter_(-1, boundary_2, portion_in_right_2)

        s_all_portion_in_right = s_all_portion_in_right_1 + s_all_portion_in_right_2
        s_shift_logits = torch.log(s_all_portion_in_right)
        # s_shift_logits = torch.where(s_all_portion_in_right == 0, torch.tensor(-float('inf')), s_all_portion_in_right)
        
        if message == 0:
            s_shift_logits = torch.flip(s_shift_logits, dims=[-1])
        # shift_logits = torch.gather(s_shift_logits, -1, shuffle_code.unshuffle)
        shift_logits = torch.gather(s_shift_logits, -1, torch.argsort(shuffle_code, dim=-1))
        return shift_logits + p_logits

if __name__ == "__main__":
    n = 100
    total = 100
    batch_size = 1  
    psi = 0.5
    device='cpu'
    
    result_list_cover = []
    result_list_stego = []
    
    import random
    import numpy as np
        
    for index in range(100):
        torch.manual_seed(index)
        
        random_numbers = torch.rand(n)
        scaled_numbers = random_numbers / torch.sum(random_numbers) * total
        scaled_numbers = scaled_numbers.unsqueeze(0)
        
        message = random.choice([0, 1])
        
        sequence = torch.arange(n, device=device)
        shuffled_sequence = sequence[torch.randperm(n, device=device)]
        shuffled_sequence = shuffled_sequence.unsqueeze(0)
        
        psi_reorganize = Psi_Reorganize(psi)
        rng = [torch.Generator(device=device).manual_seed(i) for i in range(batch_size)]
        
        reorganizeed_logits = psi_reorganize.reorganize_logits(shuffled_sequence, scaled_numbers, message)
    
        p = F.softmax(scaled_numbers, dim=-1).numpy().squeeze()
        s_p = F.softmax(reorganizeed_logits, dim=-1).numpy().squeeze()
        
        # 从 p 中模拟随机采样
        sampled_from_p = np.random.choice(n, p=p)
        
        # 从 s_p 中模拟随机采样
        sampled_from_s_p = np.random.choice(n, p=s_p)
        
        result_list_cover.append(p[sampled_from_p])
        result_list_stego.append(p[sampled_from_s_p])
        
    print(np.mean(result_list_cover), min(result_list_cover), max(result_list_cover))
    print(np.mean(result_list_stego), min(result_list_stego), max(result_list_stego))        