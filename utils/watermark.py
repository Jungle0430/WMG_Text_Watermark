from __future__ import annotations
import argparse
import random
import torch
import math
import numpy as np
import collections
import scipy.stats
from typing import List
from tokenizers import Tokenizer
from functools import lru_cache
from itertools import chain, combinations, tee
from vllm.sampling_params import SamplingParams
from transformers import PreTrainedTokenizer, LogitsProcessor

from utils.normalizers import normalization_strategy_lookup
from utils.alternative_prf_schemes import prf_lookup, seeding_scheme_lookup

# better bool flag type for argparse
def str2bool(v):
    if isinstance(v, bool):
        return v
    
    true_values = {"yes", "true", "t", "y", "1"}
    false_values = {"no", "false", "f", "n", "0"}
    
    lower_v = v.lower()
    if lower_v in true_values:
        return True
    elif lower_v in false_values:
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")

def sample_message(msg_length, use_ecc, ecc_params=None):
    msg_decimal = random.getrandbits(msg_length)
    msg_binary = f"{msg_decimal:0{msg_length}b}"
    
    if use_ecc:
        rm = reedmuller.ReedMuller(2, 5)
        msg_encoded = ''.join(map(str, rm.encode(list(map(int, msg_binary)))))
    else:
        msg_encoded = msg_binary

    return msg_binary, msg_encoded

def input_check(tokenizer: PreTrainedTokenizer,
                context_tokens: List[int], 
                input_truncation_strategy: str="completion_length",
                input_filtering_strategy: str="completion_length",
                min_prompt_tokens: int=50,
                max_new_tokens: int=200,
                truncate_input_for_prompt: bool=True) -> List[int]:
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    pad_token_id = tokenizer.pad_token_id

    # Ensure input context meets the min_prompt_tokens requirement if specified
    if input_truncation_strategy == "prompt_length":
        if len(context_tokens) < min_prompt_tokens:
            # Pad the tokens if they are too short
            padding_length = min_prompt_tokens - len(context_tokens)
            context_tokens = context_tokens + [pad_token_id] * padding_length

    # Ensure the context allows for max_new_tokens completion length if specified
    elif input_truncation_strategy == "completion_length":
        if len(context_tokens) > max_new_tokens:
            # Truncate the tokens if they are too long
            context_tokens = context_tokens[:max_new_tokens]

    # Ensure no truncation is applied if specified
    elif input_truncation_strategy == "no_truncation":
        if truncate_input_for_prompt:
            raise ValueError("Cannot truncate input for prompt if 'no_truncation' strategy is specified")
    
    else:
        raise ValueError(f"Unknown input truncation strategy {input_truncation_strategy}")

    # Additional filtering strategies for input validation
    if input_filtering_strategy == "prompt_length":
        if len(context_tokens) < min_prompt_tokens:
            # Pad the tokens if they are too short
            padding_length = min_prompt_tokens - len(context_tokens)
            context_tokens = context_tokens + [pad_token_id] * padding_length

    elif input_filtering_strategy == "completion_length":
        if len(context_tokens) > max_new_tokens:
            # Truncate the tokens if they are too long
            context_tokens = context_tokens[:max_new_tokens]

    elif input_filtering_strategy == "prompt_and_completion_length":
        if len(context_tokens) < min_prompt_tokens:
            # Pad the tokens if they are too short
            padding_length = min_prompt_tokens - len(context_tokens)
            context_tokens = context_tokens + [pad_token_id] * padding_length
        if len(context_tokens) > max_new_tokens:
            # Truncate the tokens if they are too long
            context_tokens = context_tokens[:max_new_tokens]

    elif input_filtering_strategy == "no_filter":
        pass

    else:
        raise ValueError(f"Unknown input filtering strategy {input_filtering_strategy}")

    return context_tokens 

def output_check(context_tokens: List[int],
                output_filtering_strategy: str="max_new_tokens",
                max_new_tokens: int=200) -> List[int]:
    if output_filtering_strategy == "max_new_tokens":
        context_tokens = context_tokens[:max_new_tokens]
    elif output_filtering_strategy == "no_filter":
        pass
    else:
        ValueError(f"Unknown output filtering strategy {output_filtering_strategy}")
    
    return context_tokens

def ngrams(sequence, n, pad_left=False, pad_right=False, pad_symbol=None):
    sequence = iter(sequence)
    if pad_left:
        sequence = chain((pad_symbol,) * (n - 1), sequence)
    if pad_right:
        sequence = chain(sequence, (pad_symbol,) * (n - 1))
    iterables = tee(sequence, n)

    for i, sub_iterable in enumerate(iterables):  # For each window,
        for _ in range(i):  # iterate through every order of ngrams
            next(sub_iterable, None)  # generate the ngrams within the window.
    return zip(*iterables)  # Unpack and flattens the iterables.

def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(1, len(s)+1))

class WatermarkBase:
    def __init__(
        self,
        prompt_tokens: list[int] = None,
        vocab: list[int] = None,
        gamma: float = 0.5,
        delta: float = 2.0,
        seeding_scheme: str = "simple_1",  
        select_green_tokens: bool = True, 
        radix: int = 4,  
        message_length: int = 4,
        code_length: int = 2,
        use_position_prf: bool = True,
        use_fixed_position: bool = False,
        device: str = "cuda:5",
        num_candidates: int = 4,
        **kwargs
    ):
        # Vocabulary setup
        self.vocab = vocab
        self.vocab_size = len(vocab)

        # patch now that None could now maybe be passed as seeding_scheme
        self.prompt_tokens = prompt_tokens
        if seeding_scheme is None:
            seeding_scheme = "simple_1"
        self.gamma = gamma
        self.delta = delta
        self.rng = None
        self._initialize_seeding_scheme(seeding_scheme)
        self.device = device
        self.select_green_tokens = select_green_tokens
 
        self.original_msg_length = message_length
        self.message_length = max(message_length, code_length)
        decimal = int("1" * message_length, 2)
        self.converted_msg_length = len(self._numberToBase(decimal, radix))

        if message_length <= 2:
            radix = 2
        self.message = None
        self.bit_position = None
        self.radix = radix

        assert math.floor(1 / self.gamma) >= radix, f"Only {math.floor(1 / self.gamma)} chunks available " \
                                              f"with current gamma={self.gamma}," \
                                              f"But radix is {self.radix}"
        self.converted_message = None
        self.message_char = None
        self.num_candidates = num_candidates
        self.use_position_prf = use_position_prf
        self.use_fixed_position = use_fixed_position
        self.bit_position_list = []
        self.position_increment = 0
        self.green_cnt_by_position = {i: [0 for _ in range(self.radix)] for i
                                      in range(1, self.converted_msg_length + 1)}

    def _initialize_seeding_scheme(self, seeding_scheme: str) -> None:
        """Initialize all internal settings of the seeding strategy from a colloquial, "public" name for the scheme."""
        self.prf_type, self.context_width, self.self_salt, self.hash_key = seeding_scheme_lookup(
            seeding_scheme
        )

    def _seed_rng(self, input_ids: torch.LongTensor) -> None:
        """Seed RNG from local context. Not batched, because the generators we use (like cuda.random) are not batched."""
        # Need to have enough context for seed generation
        if input_ids.shape[-1] < self.context_width:
            raise ValueError(
                f"seeding_scheme requires at least a {self.context_width} token prefix to seed the RNG."
            )

        prf_key = prf_lookup[self.prf_type](
            input_ids[-self.context_width :], salt_key=self.hash_key
        )

        if self.use_position_prf:
            position_prf_key = prf_lookup["anchored_minhash_prf"](
                input_ids[-2:], salt_key=self.hash_key
            )
        else:
            position_prf_key = prf_key
        self.prf_key = prf_key

        # seeding for bit position
        random.seed(position_prf_key % (2 ** 64 - 1))
        if self.use_fixed_position:
            self.bit_position = list(
                                range(1, self.converted_msg_length + 1)
                                )[self.position_increment % self.converted_msg_length]
        else:
            self.bit_position = random.randint(1, self.converted_msg_length)
        self.message_char = self.get_current_bit(self.bit_position)
        # enable for long, interesting streams of pseudorandom numbers: print(prf_key)
        self.rng.manual_seed(prf_key % (2 ** 64 - 1))  # safeguard against overflow from long

    def _get_greenlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Seed rng based on local context width and use this information to generate ids on the green list."""
        self._seed_rng(input_ids)
        greenlist_size = int(self.vocab_size * self.gamma)
        vocab_permutation = torch.randperm(
            self.vocab_size, device=input_ids.device, generator=self.rng
        )
        candidate_greenlist = torch.chunk(vocab_permutation, math.floor(1 / self.gamma))
        return candidate_greenlist[self.message_char]

    def _get_colorlist_ids(self, input_ids: torch.LongTensor) -> torch.LongTensor:
        """Seed rng based on local context width and use this information to generate ids on the green list."""
        self._seed_rng(input_ids)
        vocab_permutation = torch.randperm(
            self.vocab_size, device=input_ids.device, generator=self.rng
        )
        colorlist = torch.chunk(vocab_permutation, math.floor(1 / self.gamma))
        return colorlist

    # @lru_cache(maxsize=2**32)
    def _get_ngram_score_cached(self, prefix: tuple[int], target: int, cand_msg=None):
        """Expensive re-seeding and sampling is cached."""
        colorlist_ids = self._get_colorlist_ids(torch.as_tensor(prefix, device=self.device))
        colorlist_flag = []
        for cl in colorlist_ids[:self.radix]:
            if target in cl:
                colorlist_flag.append(True)
            else:
                colorlist_flag.append(False)

        return colorlist_flag, self.get_current_position()

    def get_current_bit(self, bit_position):
        # embedding stage
        if self.converted_message:
            return int(self.converted_message[bit_position - 1])
        # extraction stage
        else:
            return 0

    def get_current_position(self):
        return self.bit_position

    def set_message(self, binary_msg: str = ""):
        self.message = binary_msg
        self.converted_message = self._convert_binary_to_base(binary_msg)

    def _convert_binary_to_base(self, binary_msg: str):
        decimal = int(binary_msg, 2)
        converted_msg = self._numberToBase(decimal, self.radix)
        converted_msg = "0" * (self.converted_msg_length - len(converted_msg)) + converted_msg
        return converted_msg

    def _numberToBase(self, n, b):
        if n == 0:
            return str(0)
        digits = []
        while n:
            digits.append(int(n % b))
            n //= b
        return "".join(map(str, digits[::-1]))

    def flush_position(self):
        positions = "".join(list(map(str, self.bit_position_list)))
        # self.bit_position_list = []
        self.green_cnt_by_position = {i: [0 for _ in range(self.radix)] for i
                                      in range(1, self.converted_msg_length + 1)}
        return [positions]
    
    def clear_flush(self):
        self.bit_position_list = []


class WatermarkLogitsProcessor(WatermarkBase, LogitsProcessor):
    """LogitsProcessor modifying model output scores in a pipe. Can be used in any HF pipeline to modify scores to fit the watermark,
    but can also be used as a standalone tool inserted for any model producing scores in between model outputs and next token sampler.
    """

    def __init__(self, *args, store_spike_ents: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.store_spike_ents = store_spike_ents
        self.spike_entropies = None
        self.feedback = kwargs.get('use_feedback', False)
        self.feedback_args = kwargs.get('feedback_args', {})
        if self.store_spike_ents:
            self._init_spike_entropies()

    def _init_spike_entropies(self):
        alpha = torch.exp(torch.tensor(self.delta)).item()
        gamma = self.gamma

        self.z_value = ((1 - gamma) * (alpha - 1)) / (1 - gamma + (alpha * gamma))
        self.expected_gl_coef = (gamma * alpha) / (1 - gamma + (alpha * gamma))

        # catch for overflow when bias is "infinite"
        if alpha == torch.inf:
            self.z_value = 1.0
            self.expected_gl_coef = 1.0

    def _get_spike_entropies(self):
        spike_ents = [[] for _ in range(len(self.spike_entropies))]
        for b_idx, ent_tensor_list in enumerate(self.spike_entropies):
            for ent_tensor in ent_tensor_list:
                spike_ents[b_idx].append(ent_tensor.item())
        return spike_ents

    def _get_and_clear_stored_spike_ents(self):
        spike_ents = self._get_spike_entropies()
        self.spike_entropies = None
        return spike_ents

    def _compute_spike_entropy(self, scores):
        # precomputed z value in init
        probs = scores.softmax(dim=-1)
        denoms = 1 + (self.z_value * probs)
        renormed_probs = probs / denoms
        sum_renormed_probs = renormed_probs.sum()
        return sum_renormed_probs

    def _calc_greenlist_mask(
        self, scores: torch.FloatTensor, greenlist_token_ids
    ) -> torch.BoolTensor:
        # Cannot lose loop, greenlists might have different lengths
        green_tokens_mask = torch.zeros_like(scores, dtype=torch.bool)
        for b_idx, greenlist in enumerate(greenlist_token_ids):
            if len(greenlist) > 0:
                green_tokens_mask[b_idx][greenlist] = True
        return green_tokens_mask

    def _bias_greenlist_logits(
        self, scores: torch.Tensor, colorlist_mask: torch.Tensor, greenlist_bias: float,
            denylist_flag=False
    ) -> torch.Tensor:
        if denylist_flag:
            scores[colorlist_mask] = 0
        else:
            scores[colorlist_mask] = scores[colorlist_mask] + greenlist_bias
        return scores

    def _score_rejection_sampling(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, tail_rule="fixed_compute"
    ) -> list[int]:
        sorted_scores, greedy_predictions = scores.sort(dim=-1, descending=True)

        final_greenlist = []
        for idx, prediction_candidate in enumerate(greedy_predictions):
            greenlist_ids = self._get_greenlist_ids(
                torch.cat([input_ids, prediction_candidate[None]], dim=0)
            )  # add candidate to prefix
            if prediction_candidate in greenlist_ids:  # test for consistency
                final_greenlist.append(prediction_candidate)

            # What follows below are optional early-stopping rules for efficiency
            if tail_rule == "fixed_score":
                if sorted_scores[0] - sorted_scores[idx + 1] > self.delta:
                    break
            elif tail_rule == "fixed_list_length":
                if len(final_greenlist) == 10:
                    break
            elif tail_rule == "fixed_compute":
                if idx == 40:
                    break
            else:
                pass  # do not break early
        return torch.as_tensor(final_greenlist, device=input_ids.device)


    def __call__(self, input_ids: list[int], scores: torch.FloatTensor) -> torch.FloatTensor:
        """Call with previous context as input_ids, and scores for next token."""
        input_ids = self.prompt_tokens + input_ids
        # list -> torch.Tensor
        input_ids = torch.as_tensor([input_ids], device=self.device)
        # shape [x] -> [1, x]
        scores = torch.as_tensor([scores.tolist()], device=self.device)
        self.rng = torch.Generator(device=input_ids.device) if self.rng is None else self.rng
        
        topk_values, topk_indices = torch.topk(scores, k=4, dim=-1)
        topk_probs = torch.softmax(topk_values, dim=-1)
        topk_entropy = -torch.sum(topk_probs * torch.log(topk_probs + 1e-10), dim=-1)
        normalized_entropy = (topk_entropy / torch.log(torch.tensor(4.0))).item()
        # feedback_bias = self.feedback_args.get("bias", 10)
        feedback_bias = normalized_entropy * torch.mean(topk_values, dim=-1).item()

        #TODO: batchify ecc with feedback
        list_of_greenlist_ids = [None for _ in input_ids]  # Greenlists could differ in length
        list_of_blacklist_ids = [[] for _ in input_ids]

        for b_idx, input_seq in enumerate(input_ids):
            # self_salt is false when seed_scheme is lefthash or simple_1
            if self.self_salt:
                greenlist_ids = self._score_rejection_sampling(input_seq, scores[b_idx])
            else:
                greenlist_ids = self._get_greenlist_ids(input_seq)
            list_of_greenlist_ids[b_idx] = greenlist_ids
            if self.use_fixed_position:
                self.position_increment += 1
            self.bit_position_list.append(self.bit_position)

            # logic for computing and storing spike entropies for analysis
            if self.store_spike_ents:
                if self.spike_entropies is None:
                    self.spike_entropies = [[] for _ in range(input_ids.shape[0])]
                self.spike_entropies[b_idx].append(self._compute_spike_entropy(scores[b_idx]))

            # logic for whether to expand the greenlist and suppress blacklist
            if self.feedback:
                # increment the colorlist for the current token
                context_length = self.context_width + 1 - self.self_salt
                if input_seq.shape[-1] < context_length:
                    continue
                ngram = input_seq[-context_length:]
                ngram = tuple(ngram.tolist())
                target = ngram[-1]
                prefix = ngram if self.self_salt else ngram[:-1]
                colorlist_ids = self._get_colorlist_ids(torch.as_tensor(prefix, device=self.device))
                pos = self.get_current_position()
                for c_idx, cl in enumerate(colorlist_ids[:self.radix]):
                    if target in cl:
                        self.green_cnt_by_position[pos][c_idx] += 1
                colorlist_flag, pos = self._get_ngram_score_cached(prefix, target)

                eta = self.feedback_args.get("eta", 3)
                tau = self.feedback_args.get("tau", 2)
                msg = int(self.converted_message[pos-1])
                preliminary_cond = sum(self.green_cnt_by_position[pos]) >= eta
                if preliminary_cond:
                    max_color = np.argmax(self.green_cnt_by_position[pos])
                    cond_1 = max_color != msg
                    colorlist_ids = list(colorlist_ids)
                    if cond_1:
                        # feedback_flag = True
                        list_of_blacklist_ids[b_idx] = colorlist_ids[max_color]
                        continue
                    if tau == -1:
                        continue
                    top2_color = np.argpartition(self.green_cnt_by_position[pos], -2)[-2]
                    color_cnt_diff = self.green_cnt_by_position[pos][max_color] - \
                                     self.green_cnt_by_position[pos][top2_color]

                    cond_2 = color_cnt_diff < tau + 1
                    if cond_2:
                        list_of_blacklist_ids[b_idx] = colorlist_ids[top2_color]

        green_tokens_mask = self._calc_greenlist_mask(
            scores=scores, greenlist_token_ids=list_of_greenlist_ids
        )
        scores = self._bias_greenlist_logits(
            scores=scores, colorlist_mask=green_tokens_mask,
            greenlist_bias=self.delta
        )
        if self.feedback:
            # suppress the black list when condition is satisfied
            black_tokens_mask = self._calc_greenlist_mask(
                scores=scores, greenlist_token_ids=list_of_blacklist_ids
            )
            scores = self._bias_greenlist_logits(
                scores=scores, colorlist_mask=black_tokens_mask,
                greenlist_bias=feedback_bias, denylist_flag=True
            )

        return scores.squeeze(0)


class WatermarkDetector(WatermarkBase):
    def __init__(
        self,
        *args,
        device: torch.device = None,
        tokenizer: Tokenizer = None,
        z_threshold: float = 4.0,
        normalizers: list[str] = ["unicode"],  # or also: ["unicode", "homoglyphs", "truecase"]
        ignore_repeated_ngrams: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # also configure the metrics returned/preprocessing options
        assert device, "Must pass device"
        assert tokenizer, "Need an instance of the generating tokenizer to perform detection"

        self.tokenizer = tokenizer
        self.device = device
        self.z_threshold = z_threshold
        self.rng = torch.Generator(device=self.device)

        self.normalizers = []
        for normalization_strategy in normalizers:
            self.normalizers.append(normalization_strategy_lookup(normalization_strategy))
        self.ignore_repeated_ngrams = ignore_repeated_ngrams

    def _score_sequence(
        self,
        input_ids: torch.Tensor,
        message: str = "",
        **kwargs,
    ):
        gold_message = message

        # sequential extraction
        ngram_to_watermark_lookup, frequencies_table, ngram_to_position_lookup, green_cnt_by_position, \
            position_list = self._score_ngrams_in_passage_sequential(input_ids)

        # count positions for all tokens
        position_cnt = {}
        for k, v in ngram_to_position_lookup.items():
            freq = frequencies_table[k]
            position_cnt[v] = position_cnt.get(v, 0) + freq

        # compute confidence per position
        p_val_per_position = []
        for p in range(1, self.converted_msg_length + 1):
            all_green_cnt = np.array(green_cnt_by_position[p])
            green_cnt = max(all_green_cnt)
            if position_cnt.get(p) is None:
                position_cnt[p] = 0
            T = position_cnt.get(p)
            multi_pval = self._compute_max_multinomial_p_val(green_cnt, T)
            p_val_per_position.append(multi_pval)

        # predict message
        list_decoded_msg, ran_list_decoded_msg = \
            self._predict_message(position_cnt, green_cnt_by_position, p_val_per_position)
        pred_msg = "".join(map(str, list_decoded_msg[0]))
        
        # HF-style output dictionary
        score_dict = dict()
        sampled_positions = "" if len(position_list) == 0 else "".join(list(map(str, position_list)))
        score_dict.update(dict(sampled_positions=sampled_positions))
        score_dict.update(dict(pred_message="".join(map(str, pred_msg))))
        min_val = min(position_cnt.values())
        max_val = max(position_cnt.values())
        sum_val = sum(position_cnt.values())
        score_dict.update({'min_pos_ratio': min_val / sum_val})
        score_dict.update({'max_pos_ratio': max_val / sum_val})
        score_dict.update(dict(custom_metric=-sum(p_val_per_position)))
        score_dict.update(dict(confidence_per_position=p_val_per_position))

        return score_dict

    def _compute_max_multinomial_p_val(self, observed_count, T):
        if T <= 0:
            return 1
        poiss = scipy.stats.poisson
        normal = scipy.stats.norm
        k = self.radix
        s = T
        a = observed_count - 1
        poiss_cdf_X = poiss.cdf(a, T / k)
        normal_approx_W = normal.cdf(0.5 / np.sqrt(T)) - normal.cdf(-0.5 / np.sqrt(T))
        log_max_multi_cdf = math.log(np.sqrt(2 * np.pi * T)) + k * math.log(poiss_cdf_X) + math.log(normal_approx_W)
        max_multi_cdf = np.exp(log_max_multi_cdf)
        p_val = 1 - min(1, max_multi_cdf)
        return p_val

    """
    position_cnt: dict, key: position, value: count of tokens sampled at that position
    green_cnt_by_position: dict, key: position, value: list of counts of each color at that position
    p_val_per_pos: list, probability value for each position
    """
    def _predict_message(self, position_cnt, green_cnt_by_position, p_val_per_pos):
        msg_prediction = []
        confidence_per_pos = []

        for pos in range(1, self.converted_msg_length + 1):
            # find the index (digit) with the max counts of colorlist
            p_val = p_val_per_pos[pos-1]
            if position_cnt.get(pos) is None: # no allocated tokens (may happen when T / b is small)
                print('no allocated tokens, pos: ', pos)
                position_cnt[pos] = -1
                preds = random.sample(list(range(self.radix)), 2)
                pred = preds[0]
                next_idx = preds[1]
                confidence_per_pos.append((-p_val, pred, next_idx, pos))

            else:
                green_counts = green_cnt_by_position[pos]
                pred, val = max(enumerate(green_counts), key=lambda x: (x[1], x[0]))
                sorted_idx = np.argsort(green_counts)
                max_idx, next_idx = sorted_idx[-1], sorted_idx[-2]
                confidence_per_pos.append((-p_val, max_idx, next_idx, pos))
            msg_prediction.append(pred)

        random_prediction_list = [msg_prediction]

        num_candidate_position = math.ceil(math.log2(self.num_candidates + 1))
        random.shuffle(confidence_per_pos)

        # confidence_per_pos = sorted(confidence_per_pos, key=lambda x: x[0])
        random_prediction_list = [msg_prediction]
        for idx in range(self.num_candidates):
            cand_msg = msg_prediction.copy()
            _, max_idx, next_idx, pos = confidence_per_pos[idx]
            cand_msg[pos - 1] = next_idx
            random_prediction_list.append(cand_msg)

        # sort by the least confident positions
        confidence_per_pos = sorted(confidence_per_pos, key=lambda x: x[0])[:num_candidate_position]
        msg_prediction_list = [msg_prediction]
        cnt = 0
        candidate_iter = iter(powerset(confidence_per_pos))
        while cnt < self.num_candidates:
            try:
                candidate = next(candidate_iter)
            except:
                break
            cand_msg = msg_prediction.copy()
            for _, max_idx, next_idx, pos in candidate:
                cand_msg[pos - 1] = next_idx
            msg_prediction_list.append(cand_msg)
            cnt += 1

        return msg_prediction_list, random_prediction_list

    # @lru_cache(maxsize=2**32)
    def _get_ngram_score_cached(self, prefix: tuple[int], target: int, cand_msg=None):
        """Expensive re-seeding and sampling is cached."""
        ######################
        # self.converted_message = str(cand_msg) * self.converted_msg_length
        # Handle with care, should ideally reset on __getattribute__ access to self.prf_type, self.context_width, self.self_salt, self.hash_key
        # greenlist_ids = self._get_greenlist_ids(torch.as_tensor(prefix, device=self.device))
        # return True if target in greenlist_ids else False, self.get_current_position()
        ######################
        colorlist_ids = self._get_colorlist_ids(torch.as_tensor(prefix, device=self.device))
        colorlist_flag = []
        for cl in colorlist_ids[:self.radix]:
            if target in cl:
                colorlist_flag.append(True)
            else:
                colorlist_flag.append(False)

        return colorlist_flag, self.get_current_position()

    def _score_ngrams_in_passage(self, input_ids: torch.Tensor):
        """Core function to gather all ngrams in the input and compute their watermark."""
        if len(input_ids) - self.context_width < 1:
            raise ValueError(
                f"Must have at least {1} token to score after "
                f"the first min_prefix_len={self.context_width} tokens required by the seeding scheme."
            )

        # Compute scores for all ngrams contexts in the passage:
        token_ngram_generator = ngrams(
            input_ids.cpu().tolist(), self.context_width + 1 - self.self_salt
        )
        frequencies_table = collections.Counter(token_ngram_generator)
        ngram_to_watermark_lookup = collections.defaultdict(list)
        ngram_to_position_lookup = {}
        # initialize dictionary of {position: [0, ..., r]}
        green_cnt_by_position = {i: [0 for _ in range(self.radix)] for i in range(1, self.converted_msg_length + 1)}

        for idx, ngram_example in enumerate(frequencies_table.keys()):
            prefix = ngram_example if self.self_salt else ngram_example[:-1]
            target = ngram_example[-1]
            colorlist_flag, current_position = self._get_ngram_score_cached(prefix, target)
            ngram_to_watermark_lookup[ngram_example] = colorlist_flag
            ngram_to_position_lookup[ngram_example] = current_position
            for cand_msg, flag in enumerate(colorlist_flag):
                if flag:
                    green_cnt_by_position[current_position][cand_msg] += frequencies_table[ngram_example]

        return ngram_to_watermark_lookup, frequencies_table, ngram_to_position_lookup, green_cnt_by_position

    def _score_ngrams_in_passage_sequential(self, input_ids: torch.Tensor):
        position_list = []
        frequencies_table = {}
        ngram_to_position_lookup = {}
        ngram_to_watermark_lookup = {}
        green_cnt_by_position = {i: [0 for _ in range(self.radix)] for i in range(1, self.converted_msg_length + 1)}
        increment = self.context_width - self.self_salt
        # loop through tokens to get the sampled positions
        for idx in range(self.context_width, len(input_ids) + self.self_salt):
            pos = increment % self.converted_msg_length + 1
            ngram = input_ids[idx - self.context_width: idx + 1 - self.self_salt]
            ngram = tuple(ngram.tolist())
            frequencies_table[ngram] = frequencies_table.get(ngram, 0) + 1
            target = ngram[-1]
            prefix = ngram if self.self_salt else ngram[:-1]
            if self.use_fixed_position:
                colorlist_flag, _ = self._get_ngram_score_cached(prefix, target)
            else:
                colorlist_flag, pos = self._get_ngram_score_cached(prefix, target)
            for f_idx, flag in enumerate(colorlist_flag):
                if flag:
                    green_cnt_by_position[pos][f_idx] += 1
            ngram_to_watermark_lookup[ngram] = colorlist_flag
            position_list.append(pos)
            ngram_to_position_lookup[ngram] = pos
            increment += 1

        return ngram_to_watermark_lookup, frequencies_table, ngram_to_position_lookup, green_cnt_by_position, \
            position_list

    def _get_green_at_T_booleans(self, input_ids, ngram_to_watermark_lookup) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate binary list of green vs. red per token, a separate list that ignores repeated ngrams, and a list of offsets to
        convert between both representations:
        green_token_mask = green_token_mask_unique[offsets] except for all locations where otherwise a repeat would be counted
        """
        green_token_mask, green_token_mask_unique, offsets = [], [], []
        used_ngrams = {}
        unique_ngram_idx = 0
        ngram_examples = ngrams(input_ids.cpu().tolist(), self.context_width + 1 - self.self_salt)

        for idx, ngram_example in enumerate(ngram_examples):
            green_token_mask.append(ngram_to_watermark_lookup[ngram_example])
            if self.ignore_repeated_ngrams:
                if ngram_example in used_ngrams:
                    pass
                else:
                    used_ngrams[ngram_example] = True
                    unique_ngram_idx += 1
                    green_token_mask_unique.append(ngram_to_watermark_lookup[ngram_example])
            else:
                green_token_mask_unique.append(ngram_to_watermark_lookup[ngram_example])
                unique_ngram_idx += 1
            offsets.append(unique_ngram_idx - 1)
        return (torch.tensor(green_token_mask),
                torch.tensor(green_token_mask_unique),
                torch.tensor(offsets),
                )

    def __call__(self, text: str = None, tokenized_text: list[int] = None, **kwargs) -> dict:
        assert (text is not None) ^ (
            tokenized_text is not None
        ), "Must pass either the raw or tokenized string"
        kwargs['text'] = text

        # run optional normalizers on text
        for normalizer in self.normalizers:
            text = normalizer(text)
            print(f"Text after normalization:\n\n{text}\n")

        if tokenized_text is None:
            assert self.tokenizer is not None, (
                "Watermark detection on raw string ",
                "requires an instance of the tokenizer ",
                "that was used at generation time.",
            )
            tokenized_text = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ][0].to(self.device)
            if tokenized_text[0] == self.tokenizer.bos_token_id:
                tokenized_text = tokenized_text[1:]

        else:
            # try to remove the bos_tok at beginning if it's there
            if (self.tokenizer is not None) and (tokenized_text[0] == self.tokenizer.bos_token_id):
                tokenized_text = tokenized_text[1:]
            
        score_dict = self._score_sequence(tokenized_text, **kwargs)

        return score_dict

def get_sampling_params(tokenizer: PreTrainedTokenizer,
                model,
                stop_tokens: List[int],
                request_id: str,
                prompt_tokens: List[int],
                use_position_prf: str2bool = True,
                use_fixed_position: str2bool = False,
                message_length: int = 16,
                use_feedback: str2bool = True,
                feedback_eta: int = 2,
                feedback_tau: int = 2,
                feedback_bias: float = 3,
                num_candidates: int = 4,
                gamma: float = 0.25,
                delta: float = 3,
                radix: int = 4,
                seeding_scheme: str = "lefthash",
                store_spike_ents: str2bool = True,
                use_gpu: str2bool = True,
                max_new_tokens: int = 200,
                use_sampling: str2bool = True,
                top_k: int = 15,
                top_p: float = 1.0,
                temperature: float = 0.8,
                repetition_penalty: float = 1.5,):
    
    wm_kwargs = {
            'use_position_prf': use_position_prf,
            'use_fixed_position': use_fixed_position,
            'code_length': message_length,
            'use_feedback': use_feedback,
            'feedback_args': {'eta': feedback_eta,
                              'tau': feedback_tau,
                              'bias': feedback_bias
                              }
                }

    # Construct the watermark processor
    wm_processor = WatermarkLogitsProcessor(
        vocab=list(tokenizer.get_vocab().values()),
        gamma=gamma,
        delta=delta,
        radix=radix,
        seeding_scheme=seeding_scheme,
        store_spike_ents=store_spike_ents,
        select_green_tokens=True,
        message_length=message_length,
        num_candidates=num_candidates,
        device="cuda" if (use_gpu and torch.cuda.is_available()) else "cpu",
        prompt_tokens=prompt_tokens,
        **wm_kwargs
    )

    if use_sampling:
        def logit_show(input_ids, scores):
            print("sampling with watermark")
            return scores
    
        sampling_params_without_wm = SamplingParams(top_p=top_p,
                                         top_k=top_k,
                                         temperature=temperature,
                                         repetition_penalty=repetition_penalty,
                                         max_tokens=max_new_tokens,
                                         stop_token_ids=stop_tokens,
                                         logits_processors=[logit_show])
    else:
        raise NotImplementedError("Greedy decoding not implemented yet.")

    watermark_logit_processors = [wm_processor]

    sampling_params_with_wm = SamplingParams(top_p=top_p,
                                         top_k=top_k,
                                         temperature=temperature,
                                         repetition_penalty=repetition_penalty,
                                         max_tokens=max_new_tokens,
                                         stop_token_ids=stop_tokens,
                                         logits_processors=watermark_logit_processors)

    return sampling_params_without_wm, sampling_params_with_wm, wm_processor

def detect_watermark(tokenizer: PreTrainedTokenizer,
                     text: str,
                     gamma: float=0.25,
                     seeding_scheme: str = "lefthash",
                     use_position_prf: str2bool = True,
                     use_gpu: str2bool = True,
                     num_candidates: int = 4,
                     message_length: int = 16,
                     radix: int = 4):
    
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    watermark_detector = WatermarkDetector(
        vocab=list(tokenizer.get_vocab().values()),
        gamma=gamma,
        seeding_scheme=seeding_scheme,
        device=device,
        tokenizer=tokenizer,
        message_length=message_length,
        radix=radix,
        num_candidates=num_candidates,
        use_position_prf=use_position_prf
    )
    
    detection_result = watermark_detector(text=text)
    
    return detection_result