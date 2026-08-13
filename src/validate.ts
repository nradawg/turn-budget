/**
 * Structural checks on an example, plus the two repairs a caller can ask for
 * explicitly.
 *
 * Everything here refuses rather than guesses. Training data arrives as JSON
 * that nothing type-checked, and the failure mode of guessing is not a crash:
 * it is a shard of plausible looking examples that teach the wrong thing.
 */

import { ROLES, type Role, type Turn, TurnBudgetError } from './types.js';

function isRole(value: unknown): value is Role {
  return typeof value === 'string' && (ROLES as readonly string[]).includes(value);
}

function describe(value: unknown): string {
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  return `a ${typeof value}`;
}

/** Index pairs where two neighbouring turns share a role. */
export function findAdjacentSameRole(turns: readonly Turn[]): Array<[number, number]> {
  const found: Array<[number, number]> = [];
  let previous: Turn | undefined;
  let index = 0;
  for (const turn of turns) {
    if (previous !== undefined && previous.role === turn.role) found.push([index - 1, index]);
    previous = turn;
    index += 1;
  }
  return found;
}

/**
 * Checks everything `fitExample` relies on, in the order that produces the
 * most specific message.
 */
export function validateExample(turns: readonly Turn[]): void {
  // The parameter is typed for callers who already have Turn objects, but the
  // checks run against an untyped view. Training data arrives as parsed JSON,
  // where the declared type is a claim rather than a fact.
  const list: unknown = turns;
  if (!Array.isArray(list)) {
    throw new TurnBudgetError(
      `An example must be an array of turns, but it was ${describe(list)}. Parse the record first and ` +
        `pass the message list, not the whole record.`,
      'invalidExample',
    );
  }
  if (list.length === 0) {
    throw new TurnBudgetError(
      `An example must contain at least one turn, but the array was empty. An empty example has no ` +
        `target to protect, so trimming it to a budget is not a meaningful request. Drop the record ` +
        `upstream instead.`,
      'invalidExample',
    );
  }

  let index = 0;
  for (const raw of list as unknown[]) {
    const where = `Turn ${index}`;
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
      throw new TurnBudgetError(
        `${where} is not an object. Every turn must be an object with a "role" and a "content" ` +
          `string, because both are needed to render it and to decide whether it can be dropped.`,
        'invalidExample',
        { index },
      );
    }
    const turn = raw as { role: unknown; content: unknown; supervised: unknown };
    if (!isRole(turn.role)) {
      throw new TurnBudgetError(
        `${where} has role ${JSON.stringify(turn.role)}, which is not one of "system", "user", or ` +
          `"assistant". An unknown role has no scaffolding in the template and no place in the ` +
          `alternation rules, so it cannot be rendered or budgeted. Map your dataset's role names onto ` +
          `the three supported ones before calling.`,
        'invalidExample',
        { index, role: turn.role },
      );
    }
    if (typeof turn.content !== 'string') {
      throw new TurnBudgetError(
        `${where} has non-string content (${describe(turn.content)}). Content is concatenated into the ` +
          `rendered example, so a non-string would be stringified into the training text and charged ` +
          `against the budget as if it were real text. Serialise structured content yourself so you ` +
          `control how it reads.`,
        'invalidExample',
        { index },
      );
    }
    if (turn.supervised !== undefined && typeof turn.supervised !== 'boolean') {
      throw new TurnBudgetError(
        `${where} has a non-boolean "supervised" flag (${describe(turn.supervised)}). This flag decides ` +
          `which turns may never be dropped, so a truthy string or a stray 0 would quietly change what ` +
          `the trimmer is allowed to protect. Pass true or false.`,
        'invalidExample',
        { index },
      );
    }
    if (turn.supervised === true && turn.content.trim() === '') {
      throw new TurnBudgetError(
        `${where} is marked supervised but its content is empty or whitespace only. Training on an ` +
          `empty target teaches the model that the correct reply to this context is nothing at all. ` +
          `Either drop the example or unmark the turn.`,
        'invalidExample',
        { index },
      );
    }
    if (turn.role === 'system' && index > 0) {
      throw new TurnBudgetError(
        `${where} is a system turn, but system turns are only supported at index 0. A system turn in ` +
          `the middle of a conversation is ambiguous for trimming: it is not clear whether it governs ` +
          `the turns after it (so it must survive when they do) or belongs to the exchange around it ` +
          `(so it goes when that exchange goes). Fold it into the leading system turn, or into the ` +
          `user turn it precedes.`,
        'invalidExample',
        { index },
      );
    }
    if (turn.role === 'system' && turn.supervised === true) {
      throw new TurnBudgetError(
        `${where} is a system turn marked supervised. The system turn is the instruction, not the ` +
          `target, and training on it teaches the model to emit its own system prompt before answering. ` +
          `Mark the assistant turns instead.`,
        'invalidExample',
        { index },
      );
    }
    index += 1;
  }

  const adjacent = findAdjacentSameRole(turns);
  const firstAdjacent = adjacent[0];
  if (firstAdjacent !== undefined) {
    const [a, b] = firstAdjacent;
    const role = turns[b]?.role ?? 'unknown';
    throw new TurnBudgetError(
      `Turns ${a} and ${b} are both "${role}", and the renderer folds neighbouring turns that share a ` +
        `role into a single turn with one header and one end marker. Trimming a list that already has ` +
        `${adjacent.length} such pair(s) would compare costs against boundaries that will not survive ` +
        `rendering, and the result would be over budget by whatever the folded scaffolding was worth. ` +
        `Call mergeAdjacentTurns to fold them yourself, with a joiner you have chosen, so the example ` +
        `you budget is the example you train on.`,
      'ambiguousMerge',
      { pairs: adjacent },
    );
  }

  const systemCount = turns[0]?.role === 'system' ? 1 : 0;
  const first = turns[systemCount];
  if (first === undefined) {
    throw new TurnBudgetError(
      `The example contains a system turn and nothing else. There is no exchange to trim and no ` +
        `target to train on. Drop the record upstream.`,
      'invalidExample',
    );
  }
  if (first.role !== 'user') {
    throw new TurnBudgetError(
      `The first non-system turn is "${first.role}", but an example must open with a user turn. An ` +
        `example that starts with an assistant turn trains the model to produce an answer to a question ` +
        `it was never shown, which is exactly what a careless trim produces. If this came out of a ` +
        `trimmer, trim by whole exchanges instead of by turns.`,
      'invalidExample',
      { index: systemCount, role: first.role },
    );
  }

  let supervisedCount = 0;
  for (const turn of turns) if (turn.supervised === true) supervisedCount += 1;
  if (supervisedCount === 0) {
    throw new TurnBudgetError(
      `No turn in this example is marked supervised, so there is no span to protect and every turn ` +
        `looks equally droppable. Guessing here is the whole problem: "the last assistant turn" and ` +
        `"every assistant turn" are both common recipes and they produce different floors. Call ` +
        `markSupervised with the recipe you want, or set the flag yourself.`,
      'noSupervisedTurn',
    );
  }
}

/**
 * Folds neighbouring turns that share a role into one, with an explicit
 * joiner.
 *
 * This is a repair the caller asks for, not one `fitExample` performs. The
 * joiner changes the text the model is trained on, and there is no joiner
 * that is right for every dataset.
 */
export function mergeAdjacentTurns(turns: readonly Turn[], joiner = '\n\n'): Turn[] {
  if (typeof joiner !== 'string') {
    throw new TurnBudgetError(
      `The joiner passed to mergeAdjacentTurns must be a string, but it was ${typeof joiner}. It is ` +
        `inserted into the training text, so it has to be text you chose.`,
      'badConfig',
    );
  }
  const merged: Turn[] = [];
  let index = 0;
  for (const turn of turns) {
    const previous = merged[merged.length - 1];
    if (previous !== undefined && previous.role === turn.role) {
      // Merging turns with different supervision is not a formatting
      // decision. One combined turn has one flag, and either choice changes
      // which tokens carry loss: promoting drags unsupervised text into the
      // target, demoting throws the target away.
      if ((previous.supervised === true) !== (turn.supervised === true)) {
        throw new TurnBudgetError(
          `Turn ${index} would merge into the turn before it, but one of the two is supervised and the ` +
            `other is not. The merged turn can only carry one flag, and both answers are wrong: marking ` +
            `it supervised trains the model on text you did not choose as a target, and leaving it ` +
            `unsupervised throws away a target you did choose. Split the example, or set the two flags ` +
            `to agree before merging.`,
          'ambiguousMerge',
          { index },
        );
      }
      previous.content = previous.content + joiner + turn.content;
    } else {
      merged.push({ ...turn });
    }
    index += 1;
  }
  return merged;
}

export type SupervisionRecipe = 'all-assistant' | 'last-assistant';

/**
 * Returns a copy with the supervised flag set by a named recipe.
 *
 * Exists so the recipe is written down in the calling code. `fitExample`
 * refuses an unmarked example rather than applying one of these silently,
 * because the two recipes produce different floors and therefore different
 * trims.
 */
export function markSupervised(turns: readonly Turn[], recipe: SupervisionRecipe): Turn[] {
  if (recipe !== 'all-assistant' && recipe !== 'last-assistant') {
    throw new TurnBudgetError(
      `Unknown supervision recipe ${JSON.stringify(recipe)}. Pass "all-assistant" to train on every ` +
        `assistant turn, or "last-assistant" to train only on the final one.`,
      'badConfig',
    );
  }
  let lastAssistant = -1;
  let index = 0;
  for (const turn of turns) {
    if (turn.role === 'assistant') lastAssistant = index;
    index += 1;
  }
  if (lastAssistant === -1) {
    throw new TurnBudgetError(
      `This example has no assistant turn, so neither supervision recipe has anything to mark. An ` +
        `example with no assistant reply has no target and cannot be trained on. Drop the record.`,
      'invalidExample',
    );
  }
  const out: Turn[] = [];
  index = 0;
  for (const turn of turns) {
    const supervised =
      turn.role === 'assistant' && (recipe === 'all-assistant' || index === lastAssistant);
    out.push({ ...turn, supervised });
    index += 1;
  }
  return out;
}
