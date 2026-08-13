/**
 * turn-budget: trim an oversized chat training example to a token budget
 * without destroying the supervised span.
 *
 * The trimmer everyone writes first drops turns off the front of the list
 * until the concatenated text fits. It measures the raw turn strings, and it
 * removes one turn at a time. Both of those are wrong, and neither failure
 * announces itself.
 *
 * REMOVING ONE TURN BREAKS THE CONVERSATION. Take an alternating example and
 * drop the user turn at the front, then the next one:
 *
 *   user:      "what is the capital of France?"     <- dropped
 *   assistant: "Paris."
 *   user:      "and of Spain?"                      <- dropped
 *   assistant: "Madrid."
 *
 * What is left is two assistant turns side by side. Chat templates that
 * require strict alternation fold same-role neighbours into a single turn,
 * so the rendered example is one assistant turn reading "Paris.\n\nMadrid."
 * with one header and one end marker. The boundary is gone. The example is
 * still well formed, still renders, still trains, and it teaches the model to
 * continue answering questions that were never in the prompt.
 *
 * COUNTING THE CONTENT IS NOT COUNTING THE EXAMPLE. A chat template wraps
 * scaffolding around every turn: a role header, an end-of-turn marker, and a
 * separator between neighbours. Charge the template once, as a flat overhead,
 * and a twenty turn example is short by nineteen copies of it. The trimmer
 * reports that the example fits, the trainer measures the real sequence and
 * truncates the overflow off the end, and the end is where the answer is.
 *
 * This module removes whole exchanges instead of turns, so what survives
 * always alternates and always opens on a user turn; charges the scaffolding
 * once per turn; decides on a count of the finished rendered string rather
 * than a sum of parts; never drops or truncates a supervised turn, and
 * reports failure when the supervised span alone will not fit; and returns
 * the loss ranges into the rendered text, with the end-of-turn marker inside
 * them, so the model is trained to stop.
 *
 *   import { fitExample } from 'turn-budget';
 *
 *   const fitted = fitExample(example, {
 *     budget: 4096,
 *     counter: (text) => tokenizer.encode(text).length,
 *     keepLeadingExchanges: 1,
 *   });
 */

export {
  type ChatTemplate,
  type RenderedExample,
  type Role,
  ROLES,
  type SupervisedRange,
  type TemplateOptions,
  type TokenCounter,
  type Turn,
  TurnBudgetError,
  type TurnBudgetErrorCode,
} from './types.js';

export {
  additiveCost,
  countText,
  DEFAULT_TEMPLATE,
  estimateTokens,
  measureScaffold,
  renderExample,
  resolveTemplate,
  type ScaffoldCost,
} from './template.js';

export {
  findAdjacentSameRole,
  markSupervised,
  mergeAdjacentTurns,
  type SupervisionRecipe,
  validateExample,
} from './validate.js';

export { type FitAttempt, fitExample, type FitOptions, type FitResult, tryFitExample } from './fit.js';
