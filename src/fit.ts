/**
 * The trimmer.
 *
 * The obvious implementation drops turns off the front of the list until the
 * concatenated content fits. It is wrong twice.
 *
 * First, a turn is not a unit of removal. Drop one user turn out of an
 * alternating conversation and the assistant turn before it becomes adjacent
 * to the assistant turn after it. The renderer folds same-role neighbours
 * into one turn, so the two replies are now one reply, and the question that
 * separated them is gone. The example still looks fine: correct roles,
 * plausible text, no error anywhere. It teaches the model to answer a
 * question it was never shown. The unit of removal here is an exchange: a
 * user turn together with the reply to it, so what survives always alternates
 * and always opens on a user turn.
 *
 * Second, the budget has to be spent on the rendered sequence, not on the
 * content. Every turn pays for its own scaffolding, so a trim that charges
 * the template once produces an example that fits the budget it was measured
 * against and overruns the one the trainer enforces. Costs here are per turn,
 * and the number compared against the budget is a count of the finished
 * render.
 *
 * What is never dropped is the supervised span, because that is the target.
 * When the target does not fit, this module says so instead of trimming into
 * it: an example truncated through its answer is worse than no example, since
 * it trains the model to stop mid sentence.
 */

import {
  additiveCost,
  countText,
  estimateTokens,
  measureScaffold,
  renderExample,
  resolveTemplate,
  type ScaffoldCost,
} from './template.js';
import {
  type ChatTemplate,
  type SupervisedRange,
  type TemplateOptions,
  type TokenCounter,
  type Turn,
  TurnBudgetError,
} from './types.js';
import { findAdjacentSameRole, validateExample } from './validate.js';

export interface FitOptions {
  /** Maximum tokens the rendered example may occupy. */
  budget: number;
  /**
   * REQUIRED. The tokenizer the trainer will use.
   *
   * There is deliberately no default. A budget is only as good as the number
   * it is compared against, and an estimate that is wrong by 20 percent turns
   * "this fits" into a guess that the training run resolves by truncating the
   * end of the sequence, which is where the answer is.
   */
  counter: TokenCounter;
  /** The renderer to model. Defaults to DEFAULT_TEMPLATE. */
  template?: TemplateOptions;
  /**
   * Exchanges before the supervised span that must survive.
   *
   * Raises the floor: if they do not fit, that is an error rather than
   * something to trim, because a caller who asks for two turns of context is
   * usually asking for the context the answer refers back to.
   */
  keepLeadingExchanges?: number;
}

export interface FitResult {
  /** The kept turns, in order. Always alternating, always opening on user. */
  turns: Turn[];
  /** Index of each kept turn in the original example. */
  keptIndexes: number[];
  /** The rendered example, exactly as the modelled renderer would produce it. */
  text: string;
  /** countText(counter, text). Guaranteed to be at most `budget`. */
  tokens: number;
  /** Loss ranges into `text`. `turn` is the index in the ORIGINAL example. */
  supervised: SupervisedRange[];
  /** Exchanges removed from the front. */
  droppedLeading: number;
  /** Exchanges removed from the back. */
  droppedTrailing: number;
  /** Tokens the template scaffolding costs across the kept turns. */
  scaffoldTokens: number;
  /** The fully resolved template that produced `text`. */
  template: ChatTemplate;
}

export type FitAttempt =
  | { fits: true; result: FitResult }
  | {
      fits: false;
      /** Tokens the smallest legal example needs. */
      required: number;
      budget: number;
      reason: string;
    };

interface Exchange {
  start: number;
  end: number;
}

interface Plan {
  first: number;
  last: number;
}

function checkOptions(options: FitOptions): void {
  const raw: unknown = options;
  if (typeof raw !== 'object' || raw === null) {
    throw new TurnBudgetError(
      `fitExample needs an options object with a "budget" and a "counter". Pass ` +
        `{ budget, counter } as the second argument.`,
      'badConfig',
    );
  }
  if (!Number.isSafeInteger(options.budget) || options.budget <= 0) {
    throw new TurnBudgetError(
      `The budget must be a positive integer number of tokens, but it was ${String(options.budget)}. ` +
        `A fractional or non-finite budget makes every comparison in the trimmer meaningless, and a ` +
        `budget of zero has no answer other than to reject the example. Pass the sequence length the ` +
        `trainer is configured with.`,
      'badConfig',
      { budget: options.budget },
    );
  }
  if (typeof options.counter !== 'function') {
    throw new TurnBudgetError(
      `A token counter is required, but "counter" was ${typeof options.counter}. There is no default ` +
        `on purpose: a budget enforced with a guessed token count is not a budget, and the trainer ` +
        `resolves the disagreement by truncating the end of the sequence, which is where the answer is. ` +
        `Pass the tokenizer the training run will use.`,
      'badConfig',
    );
  }
  if (options.counter === estimateTokens) {
    throw new TurnBudgetError(
      `estimateTokens is not accepted as the counter. It divides the character count by four, which is ` +
        `roughly right for English prose and wrong by a large factor for other scripts, for code, and ` +
        `for the template markers, which are usually one token each however long they are. Use it for a ` +
        `display figure, and enforce budgets with the real tokenizer.`,
      'badConfig',
    );
  }
  const keep = options.keepLeadingExchanges;
  if (keep !== undefined && (!Number.isSafeInteger(keep) || keep < 0)) {
    throw new TurnBudgetError(
      `keepLeadingExchanges must be a non-negative integer, but it was ${String(keep)}. It counts whole ` +
        `exchanges of context to preserve before the supervised span, so a fraction has no meaning.`,
      'badConfig',
      { keepLeadingExchanges: keep },
    );
  }
}

/**
 * Groups the conversation into exchanges: a user turn plus the reply to it.
 *
 * This is the unit of removal. Removing anything smaller can leave two turns
 * of the same role next to each other, which the renderer folds into one and
 * the boundary between a question and the answer to a different question
 * disappears without a trace.
 */
function buildExchanges(turns: readonly Turn[], systemCount: number): Exchange[] {
  const exchanges: Exchange[] = [];
  for (let i = systemCount; i < turns.length; i += 1) {
    const turn = turns[i];
    if (turn === undefined) break;
    if (turn.role === 'user') {
      exchanges.push({ start: i, end: i + 1 });
    } else {
      const open = exchanges[exchanges.length - 1];
      // validateExample has already established that the conversation opens
      // on a user turn and alternates, so there is always an open exchange.
      if (open !== undefined) open.end = i + 1;
    }
  }
  return exchanges;
}

function hasSupervised(turns: readonly Turn[], exchange: Exchange): boolean {
  for (let i = exchange.start; i < exchange.end; i += 1) {
    if (turns[i]?.supervised === true) return true;
  }
  return false;
}

/**
 * The order in which exchanges are given up.
 *
 * Exchanges after the last supervised turn go first: they contribute no
 * gradient at all, so every token they occupy is budget spent on nothing.
 * Only once those are gone does leading context start to go, one exchange at
 * a time, down to the floor.
 */
function buildPlans(total: number, coreLast: number, floorFirst: number): Plan[] {
  const plans: Plan[] = [];
  for (let last = total - 1; last >= coreLast; last -= 1) plans.push({ first: 0, last });
  for (let first = 1; first <= floorFirst; first += 1) plans.push({ first, last: coreLast });
  return plans;
}

function selectTurns(
  turns: readonly Turn[],
  exchanges: readonly Exchange[],
  systemCount: number,
  plan: Plan,
): { kept: Turn[]; indexes: number[] } {
  const kept: Turn[] = [];
  const indexes: number[] = [];
  for (let i = 0; i < systemCount; i += 1) {
    const turn = turns[i];
    if (turn !== undefined) {
      kept.push(turn);
      indexes.push(i);
    }
  }
  const from = exchanges[plan.first];
  const to = exchanges[plan.last];
  if (from !== undefined && to !== undefined) {
    for (let i = from.start; i < to.end; i += 1) {
      const turn = turns[i];
      if (turn !== undefined) {
        kept.push(turn);
        indexes.push(i);
      }
    }
  }
  return { kept, indexes };
}

function scaffoldCostOf(kept: readonly Turn[], scaffold: ScaffoldCost): number {
  let total = scaffold.prefix + scaffold.suffix;
  let count = 0;
  for (const turn of kept) {
    total += scaffold.turnPrefix[turn.role] + scaffold.turnSuffix[turn.role];
    count += 1;
  }
  if (count > 1) total += scaffold.separator * (count - 1);
  return total;
}

/**
 * Trims an example to fit `budget`, or throws if the supervised span cannot.
 */
export function fitExample(turns: readonly Turn[], options: FitOptions): FitResult {
  checkOptions(options);
  validateExample(turns);

  const template = resolveTemplate(options.template);
  const counter = options.counter;
  const budget = options.budget;
  const keepLeading = options.keepLeadingExchanges ?? 0;

  const systemCount = turns[0]?.role === 'system' ? 1 : 0;
  const exchanges = buildExchanges(turns, systemCount);

  let coreFirst = -1;
  let coreLast = -1;
  for (let e = 0; e < exchanges.length; e += 1) {
    const exchange = exchanges[e];
    if (exchange === undefined) continue;
    if (hasSupervised(turns, exchange)) {
      if (coreFirst < 0) coreFirst = e;
      coreLast = e;
    }
  }
  if (coreFirst < 0 || coreLast < 0) {
    throw new TurnBudgetError(
      `Every supervised turn in this example sits outside the conversation, so there is no exchange to ` +
        `protect. This should have been caught during validation; treat it as a bug in turn-budget.`,
      'invariant',
    );
  }

  const floorFirst = Math.max(0, coreFirst - keepLeading);
  const plans = buildPlans(exchanges.length, coreLast, floorFirst);

  const scaffold = measureScaffold(template, counter);
  const contentTokens = new Map<Turn, number>();
  for (const turn of turns) {
    if (!contentTokens.has(turn)) contentTokens.set(turn, countText(counter, turn.content));
  }
  const contentOf = (turn: Turn): number => contentTokens.get(turn) ?? 0;

  const measured = new Map<number, number>();
  const measure = (index: number): number => {
    const cached = measured.get(index);
    if (cached !== undefined) return cached;
    const plan = plans[index];
    if (plan === undefined) return Number.POSITIVE_INFINITY;
    const { kept } = selectTurns(turns, exchanges, systemCount, plan);
    const tokens = countText(counter, renderExample(kept, template).text);
    measured.set(index, tokens);
    return tokens;
  };

  // The additive estimate only picks a starting point. It sums per-turn
  // counts, and tokenizers merge across the joins between turns, so the sum
  // is close but not authoritative. Every decision below is made on a
  // measured render.
  let index = 0;
  while (index < plans.length) {
    const plan = plans[index];
    if (plan === undefined) break;
    const { kept } = selectTurns(turns, exchanges, systemCount, plan);
    if (additiveCost(kept, scaffold, contentOf) <= budget) break;
    index += 1;
  }
  if (index >= plans.length) index = plans.length - 1;

  while (index < plans.length && measure(index) > budget) index += 1;

  if (index >= plans.length) {
    const floorIndex = plans.length - 1;
    const required = measure(floorIndex);
    const floorPlan = plans[floorIndex];
    const floorTurns = floorPlan === undefined ? 0 : selectTurns(turns, exchanges, systemCount, floorPlan).kept.length;
    throw new TurnBudgetError(
      `The smallest legal version of this example needs ${required} tokens and the budget is ${budget}. ` +
        `That floor is ${floorTurns} turn(s): the supervised span, the exchanges it belongs to, the ` +
        `system turn, and ${keepLeading} exchange(s) of requested leading context. Nothing further can ` +
        `be removed without cutting into the target, and an example truncated through its answer trains ` +
        `the model to stop mid sentence. Raise the budget, lower keepLeadingExchanges, shorten the ` +
        `supervised turns at the source, or drop this example with tryFitExample.`,
      'supervisedSpanTooLarge',
      { required, budget, floorTurns, keepLeadingExchanges: keepLeading },
    );
  }

  // Walk back toward the larger plans while they still measure as fitting.
  // The additive estimate can overshoot as easily as it undershoots, and
  // giving up context that would have fit costs the example real signal.
  while (index > 0 && measure(index - 1) <= budget) index -= 1;

  const chosen = plans[index];
  if (chosen === undefined) {
    throw new TurnBudgetError(
      `The trimmer selected a plan that does not exist. Treat this as a bug in turn-budget.`,
      'invariant',
    );
  }

  const { kept, indexes } = selectTurns(turns, exchanges, systemCount, chosen);
  const rendered = renderExample(kept, template);
  const tokens = measure(index);

  assertOutputIsSound(turns, kept, rendered.merges, rendered.supervised.length, tokens, budget);

  const supervised: SupervisedRange[] = rendered.supervised.map((range) => ({
    turn: indexes[range.turn] ?? range.turn,
    start: range.start,
    end: range.end,
  }));

  return {
    turns: kept,
    keptIndexes: indexes,
    text: rendered.text,
    tokens,
    supervised,
    droppedLeading: chosen.first,
    droppedTrailing: exchanges.length - 1 - chosen.last,
    scaffoldTokens: scaffoldCostOf(kept, scaffold),
    template,
  };
}

/**
 * Checks the guarantees on the way out.
 *
 * Every path above is meant to preserve these, so a failure here is a bug in
 * this module. Finding it in a test run is much cheaper than finding it as a
 * model that answers questions nobody asked.
 */
function assertOutputIsSound(
  original: readonly Turn[],
  kept: readonly Turn[],
  merges: readonly number[],
  supervisedRanges: number,
  tokens: number,
  budget: number,
): void {
  if (merges.length > 0) {
    throw new TurnBudgetError(
      `The trimmed example still has neighbouring turns that share a role, so the renderer would fold ` +
        `${merges.length} boundary point(s) away. Treat this as a bug in turn-budget.`,
      'invariant',
      { merges },
    );
  }
  const adjacent = findAdjacentSameRole(kept);
  if (adjacent.length > 0) {
    throw new TurnBudgetError(
      `The trimmed example does not alternate. Treat this as a bug in turn-budget.`,
      'invariant',
      { pairs: adjacent },
    );
  }
  const head = kept[0];
  const opening = head?.role === 'system' ? kept[1] : head;
  if (opening === undefined || opening.role !== 'user') {
    throw new TurnBudgetError(
      `The trimmed example does not open on a user turn, so it would train an answer to a question the ` +
        `model was never shown. Treat this as a bug in turn-budget.`,
      'invariant',
    );
  }
  let expected = 0;
  for (const turn of original) if (turn.supervised === true) expected += 1;
  if (supervisedRanges !== expected) {
    throw new TurnBudgetError(
      `The trimmed example carries ${supervisedRanges} loss range(s) but the input marked ${expected} ` +
        `supervised turn(s). Trimming must never touch the supervised span. Treat this as a bug in ` +
        `turn-budget.`,
      'invariant',
      { supervisedRanges, expected },
    );
  }
  if (tokens > budget) {
    throw new TurnBudgetError(
      `The trimmed example measures ${tokens} tokens against a budget of ${budget}. Treat this as a bug ` +
        `in turn-budget.`,
      'invariant',
      { tokens, budget },
    );
  }
}

/**
 * The same trim, for pipelines that would rather skip an example than crash.
 *
 * Only the "does not fit" outcome comes back as a value. A malformed example
 * or a bad option is a defect in the calling code, and swallowing it would
 * turn a fixable bug into a silently shrinking dataset.
 */
export function tryFitExample(turns: readonly Turn[], options: FitOptions): FitAttempt {
  try {
    return { fits: true, result: fitExample(turns, options) };
  } catch (error) {
    if (error instanceof TurnBudgetError && error.code === 'supervisedSpanTooLarge') {
      const detail = error.detail;
      const raw = detail === undefined ? undefined : detail['required'];
      const required = typeof raw === 'number' ? raw : 0;
      return { fits: false, required, budget: options.budget, reason: error.message };
    }
    throw error;
  }
}
