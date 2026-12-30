"""A cached, threaded client for Fireworks chat completions (and raw completions, to prefill a turn).

Responses are cached by the exact request body, so a rerun reproduces a run without traffic.
`IMPLICIT` turns reasoning off; `latent` checks that a response really carried none, since a
model that cannot disable thinking would otherwise be scored as answering in one pass.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from multihop.local import Local, is_local

URL = 'https://api.fireworks.ai/inference/v1/chat/completions'
COMPLETIONS = 'https://api.fireworks.ai/inference/v1/completions'
IMPLICIT = dict(reasoning_effort='none', temperature=0, max_tokens=48)


def model_path(model):
    return model if '/' in model else f'accounts/fireworks/models/{model}'


def latent(response):
    return not response['reasoning'] and not response['reasoning_tokens']


class Client:
    def __init__(self, cache, threads=32, key=None):
        self.cache, self.threads = cache, threads
        self.key = key or os.environ.get('FIREWORKS_API_KEY')
        if not self.key:
            raise RuntimeError('set FIREWORKS_API_KEY')

    def chat(self, model, messages, **params):
        """A chat completion; with messages None, a plain completion of params['prompt'], whose raw
        chat template lets the model's turn be prefilled."""
        body = dict(model=model_path(model), **({} if messages is None else dict(messages=messages)), **params)
        key = 'fireworks:' + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if (cached := self.cache.get(key)) is not None:
            return cached
        request = Request(COMPLETIONS if messages is None else URL, json.dumps(body).encode(), {
            'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json'})
        for attempt in range(20):
            try:
                with urlopen(request, timeout=300) as response:
                    data = json.load(response)
                break
            except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
                # A served model briefly answers 404 while it is redeployed; a wrong name keeps answering it.
                transient = not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504) or (
                    exc.code == 404 and attempt < 5)
                if attempt == 19 or not transient:
                    detail = exc.read().decode(errors='replace')[:500] if isinstance(exc, HTTPError) else ''
                    raise RuntimeError(f'{model}: {exc} {detail}') from exc
                time.sleep(min(60, 2 ** attempt))
        choice, usage = data['choices'][0], data.get('usage') or {}
        message = choice.get('message') or dict(content=choice.get('text'))
        result = dict(content=message.get('content') or '',
                      reasoning=message.get('reasoning_content') or '',
                      reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                      completion_tokens=usage.get('completion_tokens'), finish=choice.get('finish_reason'),
                      model=data.get('model'), prompt_tokens=usage.get('prompt_tokens'),
                      cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
        self.cache.put(key, result)
        return result

    def map(self, jobs):
        """jobs: [(model, messages, params)] -> responses in the same order.

        Local models (hf: and hf4:, see `local`) are answered in batches on this machine, the rest by
        Fireworks, so a local model is still graded by the Fireworks judge.
        """
        out = [None] * len(jobs)
        here = [i for i, job in enumerate(jobs) if is_local(job[0])]
        if here:
            self.local = getattr(self, 'local', None) or Local(self.cache)
            for i, response in zip(here, self.local.map([jobs[i] for i in here])):
                out[i] = response
        there = [i for i, job in enumerate(jobs) if not is_local(job[0])]
        with ThreadPoolExecutor(self.threads) as pool:
            for i, response in zip(there, pool.map(lambda i: self.chat(jobs[i][0], jobs[i][1], **jobs[i][2]), there)):
                out[i] = response
        return out
