/**
 * Rendering and cost accounting.
 *
 * The naive cost model measures the raw turn strings and adds one fixed
 * allowance for "the template". That allowance is wrong by a factor of the
 * turn count, because a chat template wraps scaffolding around every single
 * turn: a role header, an end-of-turn marker, and a separator between
 * neighbours. Trim a twenty turn example to a 4096 token budget with a
 * template that costs 7 tokens per turn and the rendered sequence lands
 * about 140 tokens past the limit, which the trainer resolves by truncating
 * the tail. The tail is the assistant's answer.
 *
 * So costs here are always assembled per turn, and the number that gets
 * compared against the budget is a count of the finished rendered string.
 */

import {
  type ChatTemplate,
  type RenderedExample,
  type Role,
  type SupervisedRange,
  type TemplateOptions,
  type TokenCounter,
  type Turn,
  TurnBudgetError,
} from './types.js';

/**
 * A generic role-tagged template in the shape most open weight chat models
 * use. Override any field; the defaults are here so tests and examples have
 * something concrete, not because any particular model uses these markers.
 */
export const DEFAULT_TEMPLATE: ChatTemplate = {
  prefix: '<|begin|>\n',
  suffix: '',
  turnPrefix: { system: '<|system|>\n', user: '<|user|>\n', assistant: '<|assistant|>\n' },
  turnSuffix: { system: '<|end|>', user: '<|end|>', assistant: '<|end|>' },
  separator: '\n',
  mergeAdjacentSameRole: true,
  mergeJoiner: '\n\n',
};

/**
 * A rough estimate: four characters per token.
 *
 * Exported for display figures and capacity planning, and deliberately
 * refused by `fitExample`. Four characters per token is roughly right for
 * English prose and badly wrong for everything else: 1000 CJK characters
 * estimate at 250 tokens and cost several times that, and the marker strings
 * a template wraps around each turn are usually one token each however long
 * they are. A budget enforced with these numbers reports an example as
 * fitting and the trainer disagrees.
 */
export const estimateTokens: TokenCounter = (text) => Math.ceil(text.length / 4);

function requireString(value: unknown, field: string): string {
  if (typeof value !== 'string') {
    throw new TurnBudgetError(
      `The template field "${field}" must be a string, but it was ${describe(value)}. ` +
        `Every template field becomes part of the rendered example, so a non-string here would be ` +
        `concatenated as "undefined" or "[object Object]" and charged against the budget as real text. ` +
        `Pass a string, or omit the field to keep the default.`,
      'badConfig',
      { field },
    );
  }
  return value;
}

function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return `a ${typeof value}`;
}

/** Fills a partial template from the defaults and type-checks every field. */
export function resolveTemplate(options?: TemplateOptions): ChatTemplate {
  if (options === undefined) return { ...DEFAULT_TEMPLATE, turnPrefix: { ...DEFAULT_TEMPLATE.turnPrefix }, turnSuffix: { ...DEFAULT_TEMPLATE.turnSuffix } };
  const raw: unknown = options;
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new TurnBudgetError(
      `The "template" option must be an object of template fields, but it was ${describe(raw)}. ` +
        `Pass an object such as { separator: "\\n\\n" }, or omit the option to use DEFAULT_TEMPLATE.`,
      'badConfig',
    );
  }

  const turnPrefix = { ...DEFAULT_TEMPLATE.turnPrefix };
  const turnSuffix = { ...DEFAULT_TEMPLATE.turnSuffix };
  for (const role of ['system', 'user', 'assistant'] as const) {
    const p = options.turnPrefix?.[role];
    if (p !== undefined) turnPrefix[role] = requireString(p, `turnPrefix.${role}`);
    const s = options.turnSuffix?.[role];
    if (s !== undefined) turnSuffix[role] = requireString(s, `turnSuffix.${role}`);
  }

  if (options.mergeAdjacentSameRole !== undefined && typeof options.mergeAdjacentSameRole !== 'boolean') {
    throw new TurnBudgetError(
      `The template field "mergeAdjacentSameRole" must be a boolean, but it was ` +
        `${describe(options.mergeAdjacentSameRole)}. It describes what the downstream renderer does with ` +
        `two neighbouring turns that share a role, so a wrong value here makes every cost and every ` +
        `boundary check describe a renderer you are not using.`,
      'badConfig',
      { field: 'mergeAdjacentSameRole' },
    );
  }

  return {
    prefix: options.prefix === undefined ? DEFAULT_TEMPLATE.prefix : requireString(options.prefix, 'prefix'),
    suffix: options.suffix === undefined ? DEFAULT_TEMPLATE.suffix : requireString(options.suffix, 'suffix'),
    turnPrefix,
    turnSuffix,
    separator:
      options.separator === undefined
        ? DEFAULT_TEMPLATE.separator
        : requireString(options.separator, 'separator'),
    mergeAdjacentSameRole:
      options.mergeAdjacentSameRole === undefined
        ? DEFAULT_TEMPLATE.mergeAdjacentSameRole
        : options.mergeAdjacentSameRole,
    mergeJoiner:
      options.mergeJoiner === undefined
        ? DEFAULT_TEMPLATE.mergeJoiner
        : requireString(options.mergeJoiner, 'mergeJoiner'),
  };
}

interface Run {
  role: Role;
  entries: Array<{ index: number; turn: Turn }>;
}

/**
 * Groups turns the way the renderer will group them.
 *
 * When the renderer merges same-role neighbours, a run of three assistant
 * turns is one rendered turn with one header and one end marker. Modelling
 * that faithfully is what lets `renderExample` report the damage instead of
 * hiding it.
 */
function groupRuns(turns: readonly Turn[], merge: boolean): Run[] {
  const runs: Run[] = [];
  let current: Run | undefined;
  let index = 0;
  for (const turn of turns) {
    if (merge && current !== undefined && current.role === turn.role) {
      current.entries.push({ index, turn });
    } else {
      current = { role: turn.role, entries: [{ index, turn }] };
      runs.push(current);
    }
    index += 1;
  }
  return runs;
}

/**
 * Renders the example exactly as the modelled renderer would, and reports
 * which spans of the result carry loss.
 *
 * This is a faithful model, including the destructive part: if the turn list
 * has same-role neighbours, the merge happens here and the fold points come
 * back in `merges`. `fitExample` never produces such a list, but code that
 * trims by hand does, and this is where that becomes visible.
 */
export function renderExample(turns: readonly Turn[], template: ChatTemplate): RenderedExample {
  const runs = groupRuns(turns, template.mergeAdjacentSameRole);
  const supervised: SupervisedRange[] = [];
  const merges: number[] = [];
  let text = template.prefix;
  let firstRun = true;

  for (const run of runs) {
    if (!firstRun) text += template.separator;
    firstRun = false;
    text += template.turnPrefix[run.role];

    let position = 0;
    for (const entry of run.entries) {
      if (position > 0) {
        text += template.mergeJoiner;
        merges.push(entry.index);
      }
      const start = text.length;
      text += entry.turn.content;
      let end = text.length;
      // The closing scaffold belongs to the supervised span of the turn it
      // closes, and only the last turn of a run has one: a merged turn has
      // no end marker of its own, which is the loss of information the merge
      // represents.
      if (position === run.entries.length - 1) end += template.turnSuffix[run.role].length;
      if (entry.turn.supervised === true) supervised.push({ turn: entry.index, start, end });
      position += 1;
    }

    text += template.turnSuffix[run.role];
  }

  return { text: text + template.suffix, supervised, merges };
}

/** Token costs of the fixed parts of a template, measured once per fit. */
export interface ScaffoldCost {
  prefix: number;
  suffix: number;
  separator: number;
  turnPrefix: Record<Role, number>;
  turnSuffix: Record<Role, number>;
}

/**
 * Runs the counter and refuses anything a budget cannot be compared against.
 *
 * NaN is the dangerous one. Every comparison against NaN is false, so a
 * tokenizer that fails on one example makes the trimmer conclude that
 * nothing is over budget, drop nothing, and emit the example unchanged. That
 * turns a local tokenizer failure into a silently oversized shard that is
 * only noticed when a training run truncates it.
 */
export function countText(counter: TokenCounter, text: string): number {
  const n = counter(text);
  if (typeof n !== 'number' || !Number.isFinite(n) || n < 0 || !Number.isInteger(n)) {
    throw new TurnBudgetError(
      `The token counter returned ${String(n)} for a ${text.length} character string, and a budget ` +
        `cannot be enforced against that value. A non-integer or negative count makes the arithmetic ` +
        `meaningless, and NaN makes every comparison false, so nothing would ever be judged over budget ` +
        `and the example would ship unchanged. Fix the counter so it returns a non-negative integer for ` +
        `every input, including the empty string.`,
      'counterFault',
      { returned: n, textLength: text.length },
    );
  }
  return n;
}

export function measureScaffold(template: ChatTemplate, counter: TokenCounter): ScaffoldCost {
  const turnPrefix = { system: 0, user: 0, assistant: 0 };
  const turnSuffix = { system: 0, user: 0, assistant: 0 };
  for (const role of ['system', 'user', 'assistant'] as const) {
    turnPrefix[role] = countText(counter, template.turnPrefix[role]);
    turnSuffix[role] = countText(counter, template.turnSuffix[role]);
  }
  return {
    prefix: countText(counter, template.prefix),
    suffix: countText(counter, template.suffix),
    separator: countText(counter, template.separator),
    turnPrefix,
    turnSuffix,
  };
}

/**
 * An additive estimate of the rendered cost: every turn pays for its own
 * scaffolding, and the separator is charged once per gap rather than once
 * per example.
 *
 * Used only to choose where to start searching. Tokenizers are not additive
 * across concatenation boundaries, so the number that decides whether an
 * example fits is always a count of the finished render.
 */
export function additiveCost(
  turns: readonly Turn[],
  scaffold: ScaffoldCost,
  contentTokens: (turn: Turn) => number,
): number {
  let total = scaffold.prefix + scaffold.suffix;
  let count = 0;
  for (const turn of turns) {
    total += scaffold.turnPrefix[turn.role] + contentTokens(turn) + scaffold.turnSuffix[turn.role];
    count += 1;
  }
  if (count > 1) total += scaffold.separator * (count - 1);
  return total;
}
