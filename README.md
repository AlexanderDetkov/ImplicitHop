# ImplicitHop

Can a language model combine facts it already knows, without reasoning step by step?

Code and data for the Wikidata benchmark in
[**ImplicitHop: Evaluating knowledge integration across context and memory**](https://arxiv.org/abs/2610.41169)
by Alexander Detkov, Dashiel Karish, Matthew Oleynikov and Matt Thomson. The paper's graph benchmark is not in this repo.

> **What is the birth year of the director of Gattaca?**<br>
> Gattaca → Andrew Niccol → 1964

![Accuracy by number of hops, with facts in the prompt, in memory, and both](paper/figures/wikidata.png)

These three models compose two facts from the prompt every time, but only 37–64% of the time from
memory, even though they know each fact. From four hops on, memory gives at most 12%.

## Data

`runs/wd-20261019-v4/` holds 12,000 questions, 2,000 for each length from 1 to 6 hops, built from 30
Wikidata relations. Chains that can be answered by a shortcut are removed. The paper uses the first 200
of each length.

| file | contents |
|---|---|
| `chains.jsonl` | questions, answers and the entities along each chain |
| `edges.jsonl` | the single facts behind them |
| `entities.jsonl` | names and aliases, for grading |

## Run

Needs Python 3.11+ and a [Fireworks](https://fireworks.ai) API key. Run from the repo root:

```bash
export FIREWORKS_API_KEY=...
RUN=runs/wd-20261019-v4

python -m multihop.probe $RUN --models kimi-k3                 # which facts does the model know?
python -m multihop.evaluate $RUN --model kimi-k3               # compose them from memory
python -m multihop.abstract $RUN --model kimi-k3 --decoys 16   # compose them from the prompt
```

`probe` comes first: the other two only ask chains whose every fact the model knows.

## More

- [`docs/notes.md`](docs/notes.md): how the dataset is built, fine-tuning and retrieval experiments, all commands
- `multihop/`: the benchmark; `scripts/`: extra conditions and plots; `paper/`: figures

## Citation

```bibtex
@article{detkov2026implicithop,
  title   = {ImplicitHop: Evaluating knowledge integration across context and memory},
  author  = {Detkov, Alexander and Karish, Dashiel and Oleynikov, Matthew and Thomson, Matt},
  journal = {arXiv preprint arXiv:2610.41169},
  year    = {2026}
}
```
