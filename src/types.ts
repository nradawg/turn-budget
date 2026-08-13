/**
 * Shared vocabulary for turn-budget.
 *
 * A training example is a flat list of turns plus a mark on the turns that
 * carry loss. Everything else in this module exists to keep those two facts
 * consistent with each other while the example is being made smaller.
 */

export type Role = 'system' | 'user' | 'assistant';

export const ROLES: readonly Role[] = ['system', 'user', 'assistant'];

export interface Turn {
  role: Role;
  content: string;
  /**
   * True when this turn's tokens carry loss.
   *
   * This is the reason the module exists. Budget enforcement that does not
   * know which tokens are the target will happily trim the target, and the
   * example still looks well formed afterwards, so nothing downstream
   * complains.
   */
  supervised?: boolean;
}

/**
 * Counts tokens for a piece of rendered text.
 *
 * The unit is a string rather than a turn on purpose. Per-turn counting is
 * exactly the mistake this module is built to avoid: the scaffolding a chat
 * template wraps around every turn is part of the sequence the trainer sees,
 * so the thing that must be counted is the rendered text, not the content
 * the turn was authored with.
 */
export type TokenCounter = (text: string) => number;

/**
 * A model of the renderer that will turn these turns into one string.
 *
 * `mergeAdjacentSameRole` describes the renderer, it does not configure a
 * preference. Many chat templates require strict user and assistant
 * alternation and fold consecutive same-role messages together before
 * applying the per-turn scaffolding. When that is what the downstream
 * renderer does, this module has to know, because a trim that leaves two
 * assistant turns adjacent then silently loses a boundary.
 */
export interface ChatTemplate {
  /** Emitted once, before the first turn. */
  prefix: string;
  /** Emitted once, after the last turn. */
  suffix: string;
  /** Opening scaffold, emitted once for every turn. */
  turnPrefix: Record<Role, string>;
  /** Closing scaffold, emitted once for every turn. */
  turnSuffix: Record<Role, string>;
  /** Placed between rendered turns, so it is charged (turns - 1) times. */
  separator: string;
  /** True when the renderer folds consecutive same-role turns into one. */
  mergeAdjacentSameRole: boolean;
  /** Placed between the contents of turns that the renderer folds together. */
  mergeJoiner: string;
}

/** Every field optional, so callers override one piece of a template. */
export interface TemplateOptions {
  prefix?: string;
  suffix?: string;
  turnPrefix?: Partial<Record<Role, string>>;
  turnSuffix?: Partial<Record<Role, string>>;
  separator?: string;
  mergeAdjacentSameRole?: boolean;
  mergeJoiner?: string;
}

export type TurnBudgetErrorCode =
  /** An option is missing, out of range, or the wrong type. */
  | 'badConfig'
  /** The example is not a well formed list of turns. */
  | 'invalidExample'
  /** Two neighbouring turns share a role, so the renderer would fold them. */
  | 'ambiguousMerge'
  /** Nothing in the example carries loss, so there is no span to protect. */
  | 'noSupervisedTurn'
  /** Even the smallest legal example is over budget. */
  | 'supervisedSpanTooLarge'
  /** The counter returned something that cannot be compared to a budget. */
  | 'counterFault'
  /** This module produced output that violates its own guarantees. */
  | 'invariant';

export class TurnBudgetError extends Error {
  constructor(
    message: string,
    readonly code: TurnBudgetErrorCode,
    readonly detail?: Readonly<Record<string, unknown>>,
  ) {
    super(message);
    this.name = 'TurnBudgetError';
  }
}

/** A half open range of UTF-16 code units in a rendered example. */
export interface SupervisedRange {
  /** Index of the turn this range came from, in the array that was rendered. */
  turn: number;
  start: number;
  /** Exclusive. */
  end: number;
}

export interface RenderedExample {
  text: string;
  /**
   * Ranges of `text` that carry loss, in turn order.
   *
   * A range starts at the turn's content and runs through that turn's
   * closing scaffold. The opening scaffold is outside the range because the
   * renderer emits it as the prompt for the reply, and the closing scaffold
   * is inside it because that is where the end-of-turn marker lives. Leave
   * the marker out of the mask and the model is never trained to stop, so it
   * runs on past the end of its answer at inference time.
   */
  supervised: SupervisedRange[];
  /**
   * Indexes of turns the renderer folded into the turn before them.
   *
   * Non-empty means the rendered text has fewer turn boundaries than the
   * turn list has turns. Whatever produced that list destroyed information.
   */
  merges: number[];
}
