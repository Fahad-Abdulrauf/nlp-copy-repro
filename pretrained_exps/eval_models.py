"""Model loading + greedy generation for the pretrained evals.

One `Generator` interface over three back-ends:
  - mamba_ssm.MambaLMHeadModel : state-spaces/mamba-*, mamba2-*, transformerpp-*, mamba2attn-*
  - HF AutoModelForCausalLM     : EleutherAI/pythia-*
  - dummy/*                     : CPU stand-ins used only to test the pipeline (no torch needed)

Greedy decoding, one prompt at a time, like the authors.
"""

import random

TOKENIZER_ID = "EleutherAI/gpt-neox-20b"  # authors: shared by Pythia and all state-spaces models

KNOWN_MODELS = [
    "EleutherAI/pythia-160m", "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b",
    "state-spaces/mamba-130m", "state-spaces/mamba-370m", "state-spaces/mamba-790m",
    "state-spaces/mamba-1.4b", "state-spaces/mamba-2.8b",
    "state-spaces/mamba2-130m", "state-spaces/mamba2-370m", "state-spaces/mamba2-780m",
    "state-spaces/mamba2-1.3b", "state-spaces/mamba2-2.7b",
    # need flash-attn (rotary attention layers inside mamba_ssm)
    "state-spaces/transformerpp-2.7b", "state-spaces/mamba2attn-2.7b",
    # pipeline tests only
    "dummy/oracle", "dummy/noisy",
]

TRAIN_CONTEXT = 2048  # all of the above were pretrained on the Pile with 2048-token sequences


def is_mamba_ssm(model_id):
    return model_id.startswith("state-spaces/")


def short_name(model_id):
    return model_id.split("/")[-1]


# --------------------------------------------------------------------------------------
# tokenizers


class HFTokenizer:
    def __init__(self, tok_id=TOKENIZER_ID):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tok_id)
        self.eos_token_id = self.tok.eos_token_id

    def encode(self, text):
        return self.tok(text).input_ids

    def decode(self, ids):
        # same call the authors make (batch_decode without skipping special tokens)
        return self.tok.decode(ids)


class CharTokenizer:
    """1 char = 1 token. For dummy runs only."""

    eos_token_id = 0

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


# --------------------------------------------------------------------------------------
# generators


class HFGenerator:
    def __init__(self, model_id, dtype, tokenizer):
        import torch
        from transformers import AutoModelForCausalLM

        torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
        self.model.to("cuda").eval()
        self.tokenizer = tokenizer

    def generate(self, input_ids, max_new_tokens, stop=None, suppress_eos_first=False):
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self.tokenizer
        prompt_len = len(input_ids)

        class StopOnString(StoppingCriteria):
            # Generation would be cut at `stop` afterwards anyway, so stopping early does
            # not change the scored prediction; it only saves time.
            def __call__(self, ids, scores, **kw):
                done = stop is not None and stop in tok.decode(ids[0, prompt_len:].tolist())
                return torch.full((ids.shape[0],), done, dtype=torch.bool, device=ids.device)

        x = torch.tensor([input_ids], device="cuda")
        kwargs = {}
        if suppress_eos_first:  # authors do this for SQuAD on HF models
            kwargs["begin_suppress_tokens"] = [tok.eos_token_id]
        with torch.no_grad():
            out = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=StoppingCriteriaList([StopOnString()]),
                **kwargs,
            )
        return out[0, prompt_len:].tolist()


class MambaGenerator:
    def __init__(self, model_id, dtype, tokenizer):
        import torch
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

        torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.torch = torch
        self.model = MambaLMHeadModel.from_pretrained(model_id, device="cuda", dtype=torch_dtype)
        self.model.eval()
        self.tokenizer = tokenizer

    def generate(self, input_ids, max_new_tokens, stop=None, suppress_eos_first=False):
        # mamba_ssm's generate has no stopping criteria; like the authors we generate to
        # max_length and cut afterwards. top_k=1 is greedy (authors pass temperature=0,
        # which takes the same argmax path).
        torch = self.torch
        x = torch.tensor([input_ids], device="cuda")
        with torch.no_grad():
            out = self.model.generate(
                input_ids=x,
                max_length=len(input_ids) + max_new_tokens,
                cg=True,
                return_dict_in_generate=True,
                output_scores=False,
                enable_timing=False,
                top_k=1,
            )
        return out.sequences[0, len(input_ids):].tolist()


class DummyGenerator:
    """Answers by actually looking things up in the prompt text, so a dummy run should score
    ~100%. dummy/noisy corrupts ~5% of answer chars to exercise the char metrics."""

    def __init__(self, model_id, tokenizer):
        self.noisy = model_id == "dummy/noisy"
        self.tokenizer = tokenizer
        self.rng = random.Random(0)

    def _answer(self, prompt):
        if "\nQuestion: " in prompt:  # squad: echo the first-shot answer, just a format test
            return prompt.split("Answer: ")[1].split("\n")[0] + "\n\n"
        parts = prompt.split("\n\n")
        if len(parts) >= 3 and parts[-3] == parts[-2]:  # c4 copy
            text, first = parts[-2], parts[-1]
            return text[len(first):] + "\n\n"
        # phone book: query is the last line; find the book line with the same prefix
        query = prompt.split("\n")[-1]
        for line in prompt.split("\n"):
            if line.startswith(query) and line != query:
                return line[len(query):] + "\n"
        return "?\n"

    def generate(self, input_ids, max_new_tokens, stop=None, suppress_eos_first=False):
        ans = self._answer(self.tokenizer.decode(input_ids))
        if self.noisy:
            ans = "".join(
                (self.rng.choice("0123456789abcdefghij") if c not in "\n" and self.rng.random() < 0.05 else c)
                for c in ans
            )
        return self.tokenizer.encode(ans)[:max_new_tokens]


def load(model_id, dtype="auto"):
    """Returns (generator, tokenizer, resolved dtype)."""
    if model_id.startswith("dummy/"):
        tok = CharTokenizer()
        return DummyGenerator(model_id, tok), tok, "none"
    tok = HFTokenizer()
    if dtype == "auto":  # authors: Mamba fp16, Pythia fp32 (HF default)
        dtype = "fp16" if is_mamba_ssm(model_id) else "fp32"
    if is_mamba_ssm(model_id):
        return MambaGenerator(model_id, dtype, tok), tok, dtype
    return HFGenerator(model_id, dtype, tok), tok, dtype
