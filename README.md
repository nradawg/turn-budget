# turn-budget

Trim an oversized chat training example down to a token budget without destroying the span you are training on.

```ts
import { fitExample, markSupervised } from 'turn-budget';

const example = markSupervised(conversation, 'last-assistant');

const { text, tokens, supervised, keptIndexes } = fitExample(example, {
  budget: 4096,
  counter: (t) => tokenizer.encode(t).length,   // required, see below
  keepLeadingExchanges: 1,
});

// `text` is the rendered sequence, `tokens` is a real count of it, and
// `supervised` is the list of character ranges in `text` that carry loss.
```

`fitExample` returns the trimmed turns, the rendered string, a measured token count that is guaranteed to be at most the budget, and the loss ranges. When the supervised span alone will not fit, it throws. `tryFitExample` returns that outcome as a value instead, so a dataset job can skip the record.

## The trimmer everyone writes first

Drop turns off the front of the list until the concatenated text fits. Four lines. It is wrong twice, and neither failure raises anything.

### A turn is not a unit of removal

Take an alternating conversation and remove one user turn at a time, skipping the assistant turns because those are the target:

```
user:      "what is the capital of France?"      <- removed
assistant: "Paris."
user:      "and of Spain?"                       <- removed
assistant: "Madrid."
```

What is left is two assistant turns side by side. Chat templates that require strict user and assistant alternation fold same-role neighbours into a single turn, so the rendered example is one assistant turn:

```
<|assistant|>
Paris.

Madrid.<|end|>
```

One header, one end marker, one turn. The boundary between an answer and a completely different answer is gone, and so is the question that separated them. Nothing errors. The example renders, tokenizes, and trains. What it teaches is that after answering the question in the prompt you keep answering questions that were never asked.

The same removal usually leaves the example opening on an assistant turn, which is the same bug stated more plainly: a target with no prompt in front of it.

The fix is the unit. This module removes **exchanges**: a user turn together with the reply to it. Removing whole exchanges from the front and the back can never put two same-role turns next to each other and can never leave an assistant turn at the head, so no boundary is ever folded away. `renderExample` models the folding faithfully rather than hiding it, and `fitExample` checks its own output for folds before returning: every path is meant to preserve alternation, so a fold there is a bug in this module and belongs in a test rather than in a checkpoint.

Input is held to the same rule. An example that already contains same-role neighbours is refused, because there is no way to tell whether the author meant one turn or two, and both readings produce a different budget. `mergeAdjacentTurns` folds them with a joiner you choose, and refuses when one of the two turns is supervised and the other is not, since the merged turn can only carry one flag and either answer changes which tokens carry loss.

### Counting the content is not counting the example

A chat template wraps scaffolding around **every** turn: a role header, an end-of-turn marker, and a separator between neighbours. The obvious cost model measures the raw turn strings and adds one flat allowance for the template. That allowance is short by a factor of the turn count.

The fixture in the test suite makes the size of it concrete. A twelve turn conversation, a budget of 151 tokens, a template costing 16 to 21 tokens per turn. Charging the template once, the naive trimmer stops at eight turns and reports success. The sequence the trainer actually sees is 293 tokens, nearly twice the budget, and the trainer resolves that by truncating the overflow off the end. The end is where the answer is.

So costs here are assembled per turn, the separator is charged once per gap rather than once per example, and the number compared against the budget is a count of the finished rendered string. `additiveCost` exists only to pick a starting point for the search: tokenizers merge tokens across the joins between turns, so a sum of per-turn counts is close but never authoritative. The search starts where the estimate suggests, walks toward smaller plans while the measured render is over budget, then walks back toward larger plans while the measured render still fits. The returned `tokens` is a real count of the returned `text`.

### The supervised span is the floor

The floor is the exchange containing the first supervised turn through the exchange containing the last, plus any leading context requested with `keepLeadingExchanges`, plus the system turn. Nothing below that is reachable. When the floor is over budget, `fitExample` throws with the required and available counts rather than trimming into the target, because an example truncated through its answer teaches the model to stop mid sentence, which is worse than not training on it at all.

Above the floor, exchanges after the last supervised turn go first. They contribute no gradient, so every token they hold is budget spent on nothing. Leading context goes only after they are gone.

Supervision has to be explicit. An unmarked example is refused rather than defaulted, because "the last assistant turn" and "every assistant turn" are both ordinary recipes and they produce different floors and therefore different trims. `markSupervised` writes the choice down in your code.

### The loss ranges include the end marker

`fitExample` returns character ranges into the rendered text. A range starts at the turn's content, so the assistant header is outside it: the header is the prompt for the reply, not part of it. A range ends after that turn's closing scaffold, so the end-of-turn marker is inside it. Leave the marker out of the mask and the model is never trained to stop, and at inference time it runs straight past the end of its answer.

This is also where a folded turn shows its damage precisely. A turn that was merged into the one before it has no end marker of its own, so its range cannot contain one. `renderExample` reports the fold points in `merges`, and the range it returns for a folded turn stops at the content.

### The counter is required

There is no default. `estimateTokens` is exported and `fitExample` refuses it by identity. Four characters per token is roughly right for English prose and wrong by a large factor for other scripts, for code, and for the template markers, which are usually one token each however long they are. A budget enforced against a guess is not a budget.

The counter's return value is checked on every call. NaN is the dangerous one: every comparison against NaN is false, so a tokenizer that fails on one example makes the trimmer conclude that nothing is over budget, drop nothing, and write out an oversized record that is only noticed when a training run truncates it.

## Known limitations

**Character offsets, not token offsets.** `supervised` ranges are UTF-16 code unit offsets into the rendered string. Building a token level loss mask means mapping those offsets through your tokenizer's offset table. This module deliberately does not do that mapping, because doing it well requires the tokenizer itself.

**The renderer is modelled, not imported.** `ChatTemplate` describes a prefix, per-role scaffolding, a separator, and whether same-role neighbours fold. Templates that emit different scaffolding based on position, that inject dates or tool schemas, or that treat the first user turn specially are not expressible, and for those the rendered text here will not match what the trainer produces.

**One system turn, at the front.** A system turn anywhere else is refused rather than handled, because it is genuinely ambiguous whether it governs the turns after it or belongs to the exchange around it, and the two readings evict differently.

**No content truncation.** The only thing this module removes is whole exchanges. If your supervised turn is by itself larger than the budget, there is nothing here that will help, and the error says so.

**Search assumes monotonicity.** Plans shrink monotonically, and the backward walk stops at the first larger plan that measures over budget. A tokenizer where adding an exchange reduces the total count could leave a slightly smaller result than was strictly necessary.

**No adversarial review yet.** The test suite covers the failure modes described above and is written to make the naive implementation visibly fail, but this repo has not been through a review pass.

## Test

```bash
npm install
npm test   # 116 tests: exchange units, fold detection, per-turn scaffolding, floors, loss ranges
```

## License

MIT
