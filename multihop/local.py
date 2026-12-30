"""Local Hugging Face models behind the same calls as Fireworks ones; a model is named hf:REPO or hf4:REPO.

hf: loads the weights in bf16 and hf4: in 4-bit NF4 (bitsandbytes), so a 14B model fits in 24 GB.
A LoRA adapter follows a plus sign: hf4:Qwen/Qwen3-14B+runs/.../adapter. Generation is greedy and
batched. Reasoning off (`reasoning_effort` none) renders the chat template with thinking disabled,
and a <think> block the model writes anyway is returned as `reasoning`, so `latent` still catches
it. Responses are cached like Fireworks ones, keyed by the request and the adapter's weights, so an
adapter retrained in place never returns stale answers.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

PREFIXES = ('hf:', 'hf4:')
THINK = re.compile(r'<think>(.*?)(?:</think>|$)', re.S)


def is_local(model):
    return model.startswith(PREFIXES)


def parse(model):
    """(repo, 4-bit, adapter path or None) of a local model name."""
    kind, rest = model.split(':', 1)
    repo, _, adapter = rest.partition('+')
    return repo, kind == 'hf4', adapter or None


def digest(model):
    adapter = parse(model)[2]
    return hashlib.sha256((Path(adapter) / 'adapter_model.safetensors').read_bytes()).hexdigest() if adapter else None


def load(model):
    """(network, tokenizer) for a local model name; the network is in eval mode on the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    repo, quantized, adapter = parse(model)
    tokenizer = AutoTokenizer.from_pretrained(repo, padding_side='left')
    if tokenizer.pad_token is None:  # Llama has none; padding is masked, so any token will do
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_compute_dtype=torch.bfloat16) if quantized else None
    net = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, quantization_config=quantization,
                                               device_map='cuda')
    if adapter:
        from peft import PeftModel
        net = PeftModel.from_pretrained(net, adapter)
    return net.eval(), tokenizer


def reply(tokens, tokenizer, stops):
    """A response record, as `fireworks.Client.chat` makes, from generated token ids."""
    tokens = tokens.tolist()
    end = next((i for i, t in enumerate(tokens) if t in stops), None)
    text = tokenizer.decode(tokens[:end], skip_special_tokens=True)
    thought = THINK.search(text)
    content = text[thought.end():] if thought else text
    return dict(content=content.strip(), reasoning=thought[1].strip() if thought else '',
                reasoning_tokens=None, completion_tokens=len(tokens if end is None else tokens[:end + 1]),
                finish='length' if end is None else 'stop')


def generate(net, tokenizer, conversations, max_tokens, thinking=False, batch=32):
    """Greedy responses to chat conversations, batched by prompt length."""
    import torch
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
             for c in conversations]
    config = net.generation_config
    stops = set(config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id])
    order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        encoded = tokenizer([texts[i] for i in rows], return_tensors='pt', padding=True,
                            add_special_tokens=False).to(net.device)
        with torch.no_grad():
            generated = net.generate(**encoded, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        for i, tokens in zip(rows, generated[:, encoded.input_ids.shape[1]:]):
            out[i] = reply(tokens, tokenizer, stops)
    return out


class Local:
    """Answers requests to local models through the response cache, keeping one model loaded at a time."""

    def __init__(self, cache, batch=32, chunk=512):
        self.cache, self.batch, self.chunk = cache, batch, chunk
        self.name, self.net, self.tokenizer = None, None, None

    def use(self, model):
        """Load `model` in place of the one loaded, freeing that first: two 14B models do not fit together."""
        if model != self.name:
            import gc
            import torch
            self.net = self.tokenizer = self.name = None
            gc.collect()
            torch.cuda.empty_cache()
            self.net, self.tokenizer = load(model)
            self.name = model

    def map(self, jobs):
        """jobs: [(model, messages, params)] -> responses in the same order."""
        out, todo, digests = [None] * len(jobs), defaultdict(list), {}
        for i, (model, messages, params) in enumerate(jobs):
            if set(params) - {'reasoning_effort', 'temperature', 'max_tokens'} or params.get('temperature', 0) != 0:
                raise ValueError(f'local models answer greedily with reasoning_effort and max_tokens only: {params}')
            if model not in digests:
                digests[model] = digest(model)
            body = dict(model=model, adapter=digests[model], messages=messages, **params)
            key = 'local:' + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            if (cached := self.cache.get(key)) is not None:
                out[i] = cached
            else:
                todo[model, params.get('reasoning_effort') != 'none', params['max_tokens']].append((i, key))
        for (model, thinking, max_tokens), items in todo.items():
            self.use(model)
            for start in range(0, len(items), self.chunk):
                part = items[start:start + self.chunk]
                responses = generate(self.net, self.tokenizer, [jobs[i][1] for i, _ in part], max_tokens, thinking,
                                     self.batch)
                for (i, key), r in zip(part, responses):
                    out[i] = dict(r, model=model)
                self.cache.put_many((key, out[i]) for i, key in part)
                print(f'{model}: {start + len(part)}/{len(items)} answered', flush=True)
        return out
