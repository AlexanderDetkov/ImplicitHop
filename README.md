# Multi-hop composition of known facts

Can a model compose, in one forward pass, facts it learned separately in pretraining? The
in-context study put the facts in the prompt; here they come from the weights. We walk Wikidata,
check which single facts a model knows, and ask the composed questions with reasoning off.

## Dataset

The chains come from one Wikidata dump (`dump` turns it into a local entity store), so a build
sends no requests and is fixed to the dump's date. No model is involved.

1. **Relations** (`relations.py`). 30 relations: who made a work and what it is based on, who
   founded, owns or controls an organisation, a person's family and education, and where and
   when something began or ended. Each has at least 100 single-valued facts between popular
   entities. Categories (country, language, genre), terms of office and facts guessable from a
   name are left out.
2. **Starts.** Any item with one of the 21 relations that lead on (all but years and places) can
   start a chain; starts are drawn evenly over those relations.
3. **Walks** (`chains.py`). For each k from 1 to 6, random walks of exactly k hops. At every step
   a walk picks uniformly among the valid hops: a relation that has only ever had one value (an
   end time marks a graduation or a divorce as often as an outdated value), an entity not yet on
   the chain with an English Wikipedia article and at least 40 sitelinks, a year or place only as
   the last hop, no shortcut and no name leak (below). A walk with no valid hop left is dropped,
   and so is one through the same entities as an earlier walk. Each walk is one chain, e.g. "What
   is the birth year of the director of Gattaca?" (Gattaca → Andrew Niccol → 1964). Relations may
   repeat (the father of the father of ...), and long chains mostly do: few long walks exist
   outside family lines (royal houses, dynasties), so most chains of 5 or 6 hops follow them.
   Results are split by whether relations repeat.
4. **Balance** (`build.py`). 2,000 chains per length, with no answer above 2% and no final
   relation above 20% of a length. Walks are drawn in rounds until every length is full.

Then, per model:

- **Knowledge** (`probe`). Each fact is asked once, as the one-hop question in the chains' own
  wording ("Who is the director of Gattaca?"), with reasoning off. A chain is `usable` for the
  model when it answers all its facts correctly.
- **Composition** (`evaluate`). Only usable chains are asked, each as one question with reasoning
  off, so a miss is a failure to compose, not to recall. Models are compared on the chains usable
  for both.

Every question in every test has the same prompt: the system message "Answer with only the answer
itself (a name, a place, or a year), with no explanation. If you are not sure, give your best
guess.", then "Question: ..." and the line "Answer with only the answer itself, with no
explanation." In the in-context version the facts come before the question. Without that last
line, a model given many facts tends to reason in text and run out of its 48 tokens.

## Keeping shortcuts out

A model can answer a composed question without composing it. The dataset removes every route we
found rather than flagging it:

| shortcut | example | rule |
|---|---|---|
| guessable answer | the country of the birthplace of the author of *The Tin Drum*: Germany | no country or capital relations |
| hub answer | the founder of the birthplace of ...: Yuri Dolgorukiy | places are only answers; one answer ≤ 2% of a length |
| shorter route | a film linked to its director's birthplace | no Wikidata statement links two non-consecutive entities of a chain |
| name leak | the director of *Townsville Story* was born in Townsville; *Sony Pictures* was founded by Sony | no entity is named in an earlier entity's name |
| guessed fact | the discoverer of asteroid 251 Sophia: Johann Palisa, guessed from the number | no asteroids |
| unknown fact | a miss caused by not knowing a hop | composition is scored on usable chains only |
| visible reasoning | thinking written into the answer | reasoning off, checked for reasoning tokens |

## In-context version

`abstract` asks a model's usable chains with the knowledge moved from the weights into the prompt.
Every entity gets an invented but realistic name of its kind (`names`), and the chain's facts are
listed as "The director of The Silent Harbor is Mary Ellison." People get a first name and surname
of their Wikidata gender (a father is always a man, a mother a woman), works a title, companies a
surname and their trade ("Winslow Pictures"), universities "University of Fernwick", places a
town; the names come from fixed word lists, no surname, title or town repeats within a prompt, and
none is the name of any item in the entity store. Each prompt also lists decoy chains (4 by
default) with the same relations and the same kinds of names, all facts shuffled together. The
chain and its decoys are made the same way: every year answer, the true one included, is drawn at
random from 1800-2000, so only the named start tells the chain apart. Without decoys the answer
would be the only fact of the final relation; with them the model has to follow the chain from the
named start. Realistic names are easier than invented syllables ("Vopunvin"), which were used
before: with DeepSeek and 4 decoys, 67% against 49% of the same 98 chains at k=4, no clear
difference at k=5-6. Each hop is asked over the same facts, and accuracy is on chains whose hops
are all read correctly. Comparing it with `evaluate` on the same chains separates composing facts
from recalling them.

## Outputs

`build` writes `chains.jsonl` (question, answer, entities), `edges.jsonl` (the distinct one-hop
facts), `entities.jsonl` and `summary.json`. `probe` writes `probes/<model>/calls.jsonl` and
`summary.json`; `all_known` by k is the decay that missing knowledge alone would cause.
`evaluate` writes `evaluations/<model>/calls.jsonl` and `summary.json`; `abstract` writes
`abstract/<model>/decoys-<n>/chains.jsonl` (names, facts, question), `calls.jsonl` and `summary.json`.

Answers match when they equal a normalized label, alias or Wikipedia title of the gold entity
(or the part before a comma or parenthesis does); otherwise a judge model decides, accepting the
containing city for a district or building. Years compare as integers. GLM 5.3, gpt-oss and
inkling cannot turn reasoning off on Fireworks.

## Real names in the prompt (exploratory)

`scripts/real_context.py` is a third condition: the chain's facts in the prompt under their real
names, so the model can use both the prompt and what it knows. Decoys must then be real too (or
the famous names would give the chain away) and true (or the prompt would contradict memory):
`scripts/gen_decoys.py` walks the entity store along each chain's relations under the dataset's
rules (one value ever, 40+ sitelinks) and keeps every path; a chain gets decoys that share no
entity with it or each other and end in a different answer, and is skipped if too few exist.
Results go to `abstract-real-store/<model>/decoys-<n>/`.

## Half in the prompt, half in memory (exploratory)

`scripts/mixed_context.py` splits each chain: the first k // 2 facts are in the prompt, with
realistic invented names up to the middle entity (the bridge), which keeps its real name; the rest
of the chain must be recalled. "What is the birth year of the creator of The Shattered Mirror?"
with "The creator of The Shattered Mirror is Tina Fey." in the prompt. The prompt half comes first
because a prompt fact about a real entity would either repeat memory or contradict it. Decoys are
real paths from `gen_decoys.py`, told the same way. `scripts/memory_half.py` asks the memory half
alone, from the real bridge. Results go to `mixed/<model>/decoys-<n>/`.

## Facts taught by fine-tuning (exploratory)

`finetune` moves the facts into the weights under control: the same invented chains as the in-context
version, taught to an open model by LoRA, so the facts in the weights and in the prompt are the same
sentences about the same names, and no composed fact was ever seen. Each fact is one training
example per sentence of its relation's five statements ("The director of X is Y.", "X was directed
by Y.", "Y directed X.", ...), so no example holds two facts of a chain, and no composed question is
ever trained. Names are unique over the whole training set, from larger word lists
(`runs/names-v2.json`). A run's chains are split per length into four groups, all taught to one model:

| group | trained | asked |
|---|---|---|
| weights | every hop | with no facts; its facts in the prompt of the base model (`prompt`) and of the tuned one (`both`) |
| weights-prompt | the first k // 2 hops | the rest in the prompt |
| prompt-weights | the last k - k // 2 hops | the first k // 2 in the prompt |
| weights-memory | an invented start to the real bridge | the rest from pretraining; and from the real bridge (`memory`) |

Two more groups can replace the split ones (`--groups`). together trains every hop like weights, but
each training example is a passage stating the whole chain in one statement form, so each fact is seen
as often but always next to its chain: the condition under which separately learned facts were found
to compose (Balesni et al.'s two-hop curse). ordered trains hop i of k only into the LoRA weights of
the i-th of k equal bands of layers, so each fact is stored after the one before it.

Three additions make the tuned model a fair test, each learned the hard way on Qwen3-14B:

- **Fillers.** Facts learned only as statements are stored but not retrieved by questions: the model
  completed 97% of trained statements but answered 68% of the probe questions, mostly with another
  trained name. So 1,000 invented facts outside every chain are also trained as the one-hop question
  in the test prompt (loss on the answer only).
- **Chain questions** (`--questions`). Fillers alone lifted question recall only to about half the
  trained facts, too few for long chains to be usable, so the main recipe also trains each chain
  fact's one-hop question; the probe then checks recall of a trained question, and composed questions
  stay untrained.
- **Replay.** Invented facts alone overwrote real knowledge: the tuned model answered 14% of real
  one-hop questions the base model answered right. So 1,000 real facts the base model knows are
  trained as questions with its own answers, from another run's chains and sharing no entity with
  the tested ones (`runs/wd-20261019-v4-sample/replay-<model>.jsonl`). After every epoch, 300 held-out
  real facts are asked (`kept`) beside a sample of trained ones (`known`). A learning rate of 1e-4
  keeps far more than 2e-4 at the same recall.

Batches hold examples of about the same length, up to 600 padded tokens, and the loss is computed
at target tokens only: a 14B model in 4 bits then trains in 21 GB. Training stops once 95% of the
probed facts are known, or after 20 epochs. `tuned` asks every trained fact as a probe (a chain
counts when all are known), every prompt hop over its facts (a chain counts when all are read), and
the composed questions, with 4 decoys in every prompt. Models run locally through `local` (hf:REPO,
hf4:REPO in 4 bits, +ADAPTER), with the same prompt, greedy decoding and 48-token limit, and the
Fireworks judge. Results go to `finetune/<name>/tests/`; `scripts/plot_tuned.py` plots one run and
`scripts/plot_tuned_summary.py` the two-hop results of several. The main recipe:

```bash
python -m multihop.finetune runs/wd-20261019-v4-sample runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions \
    --model hf4:Qwen/Qwen3-14B --names runs/names-v2.json \
    --replay-rows runs/wd-20261019-v4-sample/replay-qwen3-14b.jsonl --lr 1e-4 --questions
```

### Results (sample, 50 chains per group and length)

`runs/wd-20261019-v4-sample/finetune/two-hop-summary.png` and each run's `composition.png`. With the
facts known (Qwen3-14B in 4 bits answers 97% of its trained facts' questions, Llama-3.1-8B-Instruct
95%), composition fails whenever the bridge has to be recalled from fine-tuned weights:

| two hops, chains whose facts are known | Qwen3-14B, seed 0 | seed 1 | Llama-3.1-8B |
|---|---|---|---|
| all facts in the prompt (base model) | 48/48 | 46/46 | 44/45 |
| all facts fine-tuned | 0/48 | 0/46 | 0/45 |
| fine-tuned hop → pretrained hop | 0/48 | 0/49 | 0/47 |
| the pretrained hop alone, from the real bridge (tuned model) | 23/48 | 23/49 | 17/47 |
| real two-hop chains, pretrained facts (tuned model) | 8/50 | 7/38 | 10/49 |
| prompt hop → fine-tuned hop | 6/48 | 6/49 | 1/10 |
| fine-tuned hop → prompt hop (chance about 1 in 5) | 6/48 | 3/49 | 2/25 |

Fine-tuned facts compose at 0-2% at every length up to 6 hops, against 100% at two hops and the
decoy-chance floor at six with the same facts in the prompt; the same tuned model still composes 16-20%
of real two-hop chains from pretraining. Learning a chain's facts side by side in passages (4/172 against
0/185 learned apart, two seeds, Fisher p = 0.05: a trace at most) or storing hop i in the i-th band of layers (1/89 against 0/93) does not change it.
Only a bridge named in the prompt lets a fine-tuned fact be recalled in the same pass, and rarely.
Fine-tuning costs real knowledge (one-hop facts known: Qwen 50% to 31-36%, Llama 60% to 31%), and at
lr 2e-4 far more than at 1e-4 (18% against 40%).

## Retrieval over the same facts (exploratory)

`rag` asks the invented chains of a fine-tuning run the way a RAG system would. The knowledge base
is one passage per invented fact of the run (its chain facts, trained or not, and its fillers:
4,136 passages), worded as in every prompt. BAAI/bge-base-en-v1.5 embeds them, and the 10 passages
most similar to the question (with BGE's query instruction) go into the usual prompt, best first;
the model answers with reasoning off as in every test. Besides no passages (`closed-book`) and
single-shot retrieval (`rag`), `iterative` retrieves one passage a round for the question plus the
passage taken the round before (multi-hop dense retrieval, with no text from the model, so the
answer still comes in one pass), and `oracle` swaps every missing chain fact into the retrieved 10.

With the main Qwen3-14B run (750 chains of invented facts, 150 per length; the tuned rows are the
fully trained chains the tuned model knows):

| | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|
| base, one retrieval: all hops retrieved | 2/150 | 0/150 | 0/150 | 0/150 | 0/150 |
| base, one retrieval: correct | 3/150 | 1/150 | 1/150 | 0/150 | 0/150 |
| base, iterative: all hops retrieved | 87/150 | 17/150 | 0/150 | 0/150 | 0/150 |
| base, iterative: correct | 87/150 | 16/150 | 2/150 | 1/150 | 1/150 |
| base, oracle: correct | 150/150 | 142/150 | 139/150 | 134/150 | 137/150 |
| base, oracle, another passage of the last relation | 52/52 | 42/50 | 31/42 | 34/50 | 25/38 |
| tuned, no passages | 0/48 | 0/44 | 0/43 | 0/49 | 1/44 |
| tuned, one retrieval | 5/48 | 0/44 | 1/43 | 0/49 | 1/44 |

A one-hop question finds its passage first 96% of the time and always in the top 10, and is answered
99.8% of the time. A composed question names only its start, so one retrieval finds the first hop
(99-100%) and almost never a later one, and the base model does no better than closed-book. When
retrieval does bring every hop, the model composes them: 87/87 two-hop chains retrieved iteratively,
and 66-100% with an oracle even when another passage has the last relation (chance about 30%); a
passage with the only instance of the last relation answers the question alone, so the other oracle
chains are all right. The 4 look-alike decoy chains of `tuned`'s prompts are far harder than retrieved
neighbours. The tuned model with one retrieval gets the first hop from the passage and the rest from
its weights: 5/48 at two hops, like prompt → fine-tuned hop. Results go to `finetune/<name>/rag/`.

## The whole knowledge base in the prompt (exploratory)

`longcontext` puts all 4,136 passages of `rag`'s knowledge base in every prompt (about 45k tokens,
one fixed random order) and asks each invented chain its composed question and each hop alone, with
reasoning off. Every prompt shares the facts as its prefix, so Fireworks serves them from its prompt
cache: requests carry a session id (`user`) to stay on one replica and one request warms it first.
For DeepSeek V4.1 Flash 1017, 99.2% of 169M prompt tokens were cached, and the 4,500 calls cost about
$1.40 instead of $51. On the 750 chains of the main Qwen3-14B run, counting chains whose every hop is
answered alone (97%):

| DeepSeek V4.1 Flash 1017 | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|
| all 4,136 facts in the prompt | 99/150 | 10/149 | 3/143 | 3/142 | 0/140 |
| `rag`'s oracle: the chain's facts among 10 retrieved passages | 149/150 | 141/149 | 138/143 | 134/142 | 127/140 |
| the oracle when another passage has the last relation | 51/52 | 41/49 | 33/38 | 38/46 | 20/33 |

99% of single facts are found among the 4,136, but composition over them fails from three hops,
while the same chains among 10 passages compose at 91-99%. Where in the prompt the hops sit hardly
matters at two hops (61% with the first hop first, 72% with the second first). Most wrong answers are
a value of the asked relation from some other fact; 3 of 51 name the bridge. Results go to
`finetune/<name>/longcontext/<model>/`. `scripts/plot_distractors.py` draws it with memory and the
2-128 decoy sweep of `abstract-syllables` (`memory-vs-prompt-distractors.png`).

## Layout

- `multihop/`: the dataset (`dump`, `build`, `chains`, `relations`, `wikidata`), the tests of a
  model (`probe`, `evaluate`, `abstract` with `names`, `fireworks`, `grading`), local models
  (`local`), fine-tuning (`finetune`, `tuned`) and its facts retrieved (`rag`) or all in the
  prompt (`longcontext`).
- `scripts/`: the exploratory conditions (`real_context`, `mixed_context`, `memory_half`, with decoy
  paths from `gen_decoys`), plots (`plot_*.py`, 95% Wilson intervals in `ci.py`) and inspection.
  `scripts/old/` is the first try at realistic names, replaced by `multihop/names.py`.
- `runs/wd-20261019-v4/`: the dataset, 2,000 chains per k = 1..6, and its `names.json`.
- `runs/wd-20261019-v4-sample/`: its first 200 chains per k (ids are in random order), with the
  results of DeepSeek V4.1 Flash 1017, Kimi K3 and Nemotron 3 Ultra and the plots. By condition:
  `evaluations/` memory only; `abstract/` prompt only, realistic names; `abstract-syllables/` prompt
  only, the earlier syllable names; `abstract-real-store/` real names; `mixed/` and
  `mixed-syllables/` half and half; `abstract-real/` real names with other chains as decoys and
  `*-realistic-v1/` the first realistic names, both early tries. `finetune/` holds the fine-tuning runs
  (Qwen3-14B: `qwen3-14b-questions` and `-seed1` the main recipe, `-together-questions[-seed1]`,
  `-ordered`; `-pilot`, `-replay`, `-replay-lr1e-4` and `-together` the earlier recipes; Llama:
  `llama-3.1-8b-questions`), each with its `tests/` (and `rag/`, `longcontext/` for
  `qwen3-14b-questions`), and
  `two-hop-summary.png`.
- `runs/cache/fireworks.sqlite`: every model response so far, keyed by the exact request, so
  reruns need no calls.
- `runs/old/`: superseded runs (pilots, earlier builds) and the Wikidata API cache they used.
- The entity store is not copied: on think it is `~/wikidata-dump/entities-20261019-v3.sqlite`.

## Commands

```bash
export FIREWORKS_API_KEY=...
STORE=~/wikidata-dump/entities-20261019-v3.sqlite
# Once: the entity store from a Wikidata JSON dump (dumps.wikimedia.org, 157 GB; ~50 min to convert).
python -m multihop.dump ~/wikidata-dump/wikidata-20261019-all.json.gz $STORE
python -m multihop.build $STORE runs/wd-20261019-v4
python -m multihop.probe runs/wd-20261019-v4 --models deepseek-v4p1-flash-1017
python -m multihop.evaluate runs/wd-20261019-v4 --model deepseek-v4p1-flash-1017
# The realistic names not used by any item in the store, for abstract (writes RUN/names.json).
python -m multihop.names $STORE runs/wd-20261019-v4
python -m multihop.abstract runs/wd-20261019-v4 --model deepseek-v4p1-flash-1017 --decoys 4 32
# Real names: decoy paths from the store, then the prompts (needs the full run for names).
python scripts/gen_decoys.py $STORE runs/wd-20261019-v4-sample/chains.jsonl runs/wd-20261019-v4-sample/real-decoys.json
python scripts/real_context.py runs/wd-20261019-v4-sample runs/wd-20261019-v4 deepseek-v4p1-flash-1017 32 runs/wd-20261019-v4-sample/real-decoys.json
# Half prompt, half memory (the sample needs a copy of names.json).
python scripts/mixed_context.py runs/wd-20261019-v4-sample runs/wd-20261019-v4 deepseek-v4p1-flash-1017 4 runs/wd-20261019-v4-sample/real-decoys.json
python scripts/memory_half.py runs/wd-20261019-v4-sample runs/wd-20261019-v4 deepseek-v4p1-flash-1017 4
# Fine-tuning (needs torch, transformers, peft, bitsandbytes; a 14B model in 4 bits fits a 24 GB GPU).
python -m multihop.names $STORE runs/names-v2.json
python -m multihop.probe runs/wd-20261019-v4-sample --models hf4:Qwen/Qwen3-14B
python -m multihop.evaluate runs/wd-20261019-v4-sample --model hf4:Qwen/Qwen3-14B
# Replays facts of the full run's chains (asked of the base model, so on the machine with the judge).
python -m multihop.finetune runs/wd-20261019-v4-sample runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions \
    --model hf4:Qwen/Qwen3-14B --names runs/names-v2.json --replay-from runs/wd-20261019-v4 --lr 1e-4 --questions
python -m multihop.tuned runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions
# RAG over the run's facts (needs sentence-transformers): base model, then the tuned one.
python -m multihop.rag runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions
python -m multihop.rag runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions --tuned --groups weights
# Every fact of the run in one cached prompt prefix (needs rag's contexts for the oracle comparison).
python -m multihop.longcontext runs/wd-20261019-v4-sample/finetune/qwen3-14b-questions --model deepseek-v4p1-flash-1017
python -m pytest
```

A build takes about a minute. Run everything from the project root.
