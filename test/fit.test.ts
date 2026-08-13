import { describe, expect, it } from 'vitest';
import {
  estimateTokens,
  fitExample,
  markSupervised,
  renderExample,
  resolveTemplate,
  tryFitExample,
  TurnBudgetError,
  type TokenCounter,
  type Turn,
} from '../src/index.js';

const chars: TokenCounter = (text) => text.length;

/**
 * A counter that is deliberately not additive: two tokens merge wherever a
 * turn's end marker meets the separator. Real tokenizers do this at every
 * join, which is why a sum of per-turn counts cannot be the number that
 * decides whether an example fits.
 */
const merging: TokenCounter = (text) => text.length - (text.match(/>\n/g)?.length ?? 0);

const template = resolveTemplate();

const user = (content: string, supervised = false): Turn => ({ role: 'user', content, supervised });
const assistant = (content: string, supervised = false): Turn => ({
  role: 'assistant',
  content,
  supervised,
});
const system = (content: string): Turn => ({ role: 'system', content });

function conversation(exchanges: number): Turn[] {
  const turns: Turn[] = [];
  for (let i = 0; i < exchanges; i += 1) {
    turns.push(user(`question number ${i}`));
    turns.push(assistant(`answer number ${i}`));
  }
  return turns;
}

function supervise(turns: Turn[], indexes: number[]): Turn[] {
  return turns.map((turn, i) => ({ ...turn, supervised: indexes.includes(i) }));
}

const renderCost = (turns: readonly Turn[], counter: TokenCounter = chars): number =>
  counter(renderExample(turns, template).text);

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof TurnBudgetError) return error.code;
    return `unexpected:${String(error)}`;
  }
  return 'no-error';
}

/**
 * The trimmer this module exists to replace. It counts the rendered text
 * correctly, so its only mistake is the unit: it removes one turn at a time,
 * skipping the turns that carry loss because those obviously cannot go.
 */
function naiveByTurn(turns: readonly Turn[], budget: number): Turn[] {
  const kept = turns.map((turn) => ({ ...turn }));
  while (chars(renderExample(kept, template).text) > budget) {
    const index = kept.findIndex((turn) => turn.role !== 'system' && turn.supervised !== true);
    if (index < 0) break;
    kept.splice(index, 1);
  }
  return kept;
}

/** The other half of the classic bug: the template charged once. */
function naiveFlatOverhead(turns: readonly Turn[], budget: number, overhead: number): Turn[] {
  const kept = turns.map((turn) => ({ ...turn }));
  const cost = (): number => overhead + kept.reduce((sum, turn) => sum + turn.content.length, 0);
  while (cost() > budget) {
    const index = kept.findIndex((turn) => turn.role !== 'system' && turn.supervised !== true);
    if (index < 0) break;
    kept.splice(index, 1);
  }
  return kept;
}

describe('option checking', () => {
  const turns = supervise(conversation(2), [3]);

  it('refuses a budget of zero', () => {
    expect(codeOf(() => fitExample(turns, { budget: 0, counter: chars }))).toBe('badConfig');
  });

  it('refuses a negative budget', () => {
    expect(codeOf(() => fitExample(turns, { budget: -10, counter: chars }))).toBe('badConfig');
  });

  it('refuses a fractional budget', () => {
    expect(() => fitExample(turns, { budget: 12.5, counter: chars })).toThrow(/positive integer/);
  });

  it('refuses a NaN budget', () => {
    expect(() => fitExample(turns, { budget: Number.NaN, counter: chars })).toThrow(/positive integer/);
  });

  it('refuses a missing counter', () => {
    expect(() =>
      fitExample(turns, { budget: 500 } as unknown as { budget: number; counter: TokenCounter }),
    ).toThrow(/token counter is required/);
  });

  it('refuses estimateTokens as the counter', () => {
    expect(() => fitExample(turns, { budget: 500, counter: estimateTokens })).toThrow(
      /estimateTokens is not accepted/,
    );
  });

  it('refuses a fractional keepLeadingExchanges', () => {
    expect(() => fitExample(turns, { budget: 500, counter: chars, keepLeadingExchanges: 1.5 })).toThrow(
      /non-negative integer/,
    );
  });

  it('refuses a negative keepLeadingExchanges', () => {
    expect(codeOf(() => fitExample(turns, { budget: 500, counter: chars, keepLeadingExchanges: -1 }))).toBe(
      'badConfig',
    );
  });

  it('refuses a counter that returns NaN', () => {
    expect(codeOf(() => fitExample(turns, { budget: 500, counter: () => Number.NaN }))).toBe(
      'counterFault',
    );
  });

  it('checks options before it looks at the example', () => {
    expect(codeOf(() => fitExample([], { budget: 0, counter: chars }))).toBe('badConfig');
  });
});

describe('trimming', () => {
  it('changes nothing when the example already fits', () => {
    const turns = supervise(conversation(3), [5]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    expect(fitted.turns).toEqual(turns);
    expect(fitted.droppedLeading).toBe(0);
    expect(fitted.droppedTrailing).toBe(0);
    expect(fitted.tokens).toBe(renderCost(turns));
  });

  it('gives up the tail before the head, because tail turns carry no gradient', () => {
    const turns = supervise(conversation(5), [5]);
    const budget = renderCost(turns.slice(0, 6));
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(fitted.droppedTrailing).toBe(2);
    expect(fitted.droppedLeading).toBe(0);
    expect(fitted.keptIndexes).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it('gives up leading context once the tail is gone', () => {
    const turns = supervise(conversation(5), [5]);
    const budget = renderCost(turns.slice(2, 6));
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(fitted.droppedLeading).toBe(1);
    expect(fitted.droppedTrailing).toBe(2);
    expect(fitted.keptIndexes).toEqual([2, 3, 4, 5]);
  });

  it('lands exactly on the budget when the budget is exactly a plan', () => {
    const turns = supervise(conversation(5), [5]);
    const budget = renderCost(turns.slice(2, 6));
    expect(fitExample(turns, { budget, counter: chars }).tokens).toBe(budget);
  });

  it('keeps one more exchange when one more token is available', () => {
    const turns = supervise(conversation(5), [5]);
    const tight = renderCost(turns.slice(2, 6));
    const roomy = renderCost(turns.slice(0, 6));
    expect(fitExample(turns, { budget: tight, counter: chars }).turns).toHaveLength(4);
    expect(fitExample(turns, { budget: roomy, counter: chars }).turns).toHaveLength(6);
    expect(fitExample(turns, { budget: roomy - 1, counter: chars }).turns).toHaveLength(4);
  });

  it('drops a dangling trailing user turn that carries no loss', () => {
    const turns = [user('q0'), assistant('a0'), user('q1'), assistant('a1', true), user('q2')];
    const budget = renderCost(turns.slice(0, 4));
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(fitted.keptIndexes).toEqual([0, 1, 2, 3]);
    expect(fitted.droppedTrailing).toBe(1);
  });

  it('keeps a trailing user turn that carries loss', () => {
    const turns = [user('q0'), assistant('a0'), user('q1', true)];
    const fitted = fitExample(turns, { budget: renderCost(turns.slice(2, 3)), counter: chars });
    expect(fitted.keptIndexes).toEqual([2]);
  });

  it('always keeps the system turn', () => {
    const turns = [system('You answer in one word.'), ...supervise(conversation(4), [7])];
    const budget = renderCost([turns[0] as Turn, ...turns.slice(7, 9)]);
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(fitted.turns[0]?.role).toBe('system');
    expect(fitted.keptIndexes[0]).toBe(0);
  });

  it('reports the scaffolding cost of what it kept', () => {
    const turns = supervise(conversation(3), [5]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    const content = turns.reduce((sum, turn) => sum + turn.content.length, 0);
    expect(fitted.scaffoldTokens).toBe(fitted.tokens - content);
    expect(fitted.scaffoldTokens).toBeGreaterThan(6 * 7);
  });
});

describe('the supervised span is never given up', () => {
  it('throws when the floor alone is over budget', () => {
    const turns = supervise(conversation(4), [7]);
    expect(codeOf(() => fitExample(turns, { budget: 20, counter: chars }))).toBe(
      'supervisedSpanTooLarge',
    );
  });

  it('reports the required and available token counts', () => {
    const turns = supervise(conversation(4), [7]);
    try {
      fitExample(turns, { budget: 20, counter: chars });
      expect.unreachable();
    } catch (error) {
      const e = error as TurnBudgetError;
      expect(e.message).toContain('the budget is 20');
      expect(e.detail?.['required']).toBe(renderCost(turns.slice(6, 8)));
    }
  });

  it('has nothing to give up when every assistant turn is supervised', () => {
    const turns = markSupervised(conversation(4), 'all-assistant');
    const full = renderCost(turns);
    expect(fitExample(turns, { budget: full, counter: chars }).turns).toHaveLength(8);
    expect(codeOf(() => fitExample(turns, { budget: full - 1, counter: chars }))).toBe(
      'supervisedSpanTooLarge',
    );
  });

  it('keeps every supervised turn across a sweep of budgets', () => {
    const turns = supervise(conversation(6), [7, 9]);
    const floor = renderCost(turns.slice(6, 10));
    for (let budget = floor; budget < floor + 300; budget += 7) {
      const fitted = fitExample(turns, { budget, counter: chars });
      const kept = new Set(fitted.keptIndexes);
      expect(kept.has(7)).toBe(true);
      expect(kept.has(9)).toBe(true);
    }
  });

  it('never exceeds the budget across a sweep', () => {
    const turns = supervise(conversation(6), [11]);
    const floor = renderCost(turns.slice(10, 12));
    for (let budget = floor; budget < floor + 400; budget += 3) {
      const fitted = fitExample(turns, { budget, counter: chars });
      expect(fitted.tokens).toBeLessThanOrEqual(budget);
      expect(fitted.tokens).toBe(chars(fitted.text));
    }
  });

  it('always alternates and always opens on a user turn across a sweep', () => {
    const turns = [system('rules'), ...supervise(conversation(6), [9])];
    const floor = renderCost([turns[0] as Turn, ...turns.slice(9, 11)]);
    for (let budget = floor; budget < floor + 300; budget += 5) {
      const fitted = fitExample(turns, { budget, counter: chars });
      expect(fitted.turns[0]?.role).toBe('system');
      expect(fitted.turns[1]?.role).toBe('user');
      expect(renderExample(fitted.turns, template).merges).toEqual([]);
      for (let i = 1; i < fitted.turns.length; i += 1) {
        expect(fitted.turns[i]?.role).not.toBe(fitted.turns[i - 1]?.role);
      }
    }
  });
});

describe('keepLeadingExchanges', () => {
  it('keeps the requested context even when the budget would allow less', () => {
    const turns = supervise(conversation(5), [7]);
    const budget = renderCost(turns.slice(4, 8));
    const fitted = fitExample(turns, { budget, counter: chars, keepLeadingExchanges: 1 });
    expect(fitted.keptIndexes).toEqual([4, 5, 6, 7]);
  });

  it('raises the floor, so a budget that would have worked now fails', () => {
    const turns = supervise(conversation(5), [7]);
    const budget = renderCost(turns.slice(6, 8));
    expect(fitExample(turns, { budget, counter: chars }).keptIndexes).toEqual([6, 7]);
    expect(codeOf(() => fitExample(turns, { budget, counter: chars, keepLeadingExchanges: 2 }))).toBe(
      'supervisedSpanTooLarge',
    );
  });

  it('clamps to the start when more context is requested than exists', () => {
    const turns = supervise(conversation(3), [3]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars, keepLeadingExchanges: 99 });
    expect(fitted.droppedLeading).toBe(0);
  });

  it('counts context in exchanges, not turns', () => {
    const turns = supervise(conversation(5), [9]);
    const budget = renderCost(turns.slice(6, 10));
    const fitted = fitExample(turns, { budget, counter: chars, keepLeadingExchanges: 1 });
    expect(fitted.turns).toHaveLength(4);
  });
});

describe('loss ranges', () => {
  it('reports ranges against the original turn indexes', () => {
    const turns = supervise(conversation(5), [9]);
    const budget = renderCost(turns.slice(8, 10));
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(fitted.supervised).toHaveLength(1);
    expect(fitted.supervised[0]?.turn).toBe(9);
  });

  it('slices back to the supervised content plus its end marker', () => {
    const turns = supervise(conversation(5), [9]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    const range = fitted.supervised[0];
    expect(fitted.text.slice(range?.start ?? 0, range?.end ?? 0)).toBe('answer number 4<|end|>');
  });

  it('excludes the assistant header, which is the prompt rather than the target', () => {
    const turns = supervise(conversation(2), [3]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    const range = fitted.supervised[0];
    const before = fitted.text.slice(0, range?.start ?? 0);
    expect(before.endsWith('<|assistant|>\n')).toBe(true);
  });

  it('reports one range per supervised turn', () => {
    const turns = supervise(conversation(4), [3, 5, 7]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    expect(fitted.supervised.map((r) => r.turn)).toEqual([3, 5, 7]);
  });
});

describe('the counter decides, not the estimate', () => {
  it('keeps an example the additive estimate would have trimmed', () => {
    const turns = supervise(conversation(4), [7]);
    const budget = renderCost(turns, merging);
    const fitted = fitExample(turns, { budget, counter: merging });
    // Every join between an end marker and the separator merges two
    // characters into one token, so the sum of the parts is larger than the
    // whole. A trimmer that decided on the sum would have dropped context
    // that in fact fits.
    expect(budget).toBeLessThan(renderCost(turns, chars));
    expect(fitted.droppedLeading).toBe(0);
    expect(fitted.droppedTrailing).toBe(0);
    expect(fitted.tokens).toBe(budget);
  });

  it('reports tokens that match a fresh count of the returned text', () => {
    const turns = supervise(conversation(6), [11]);
    for (const budget of [200, 260, 320, 400, 600]) {
      const fitted = fitExample(turns, { budget, counter: merging });
      expect(fitted.tokens).toBe(merging(fitted.text));
      expect(fitted.tokens).toBeLessThanOrEqual(budget);
    }
  });
});

describe('what the naive trimmer does', () => {
  const turns = supervise(conversation(6), [7, 9]);
  const budget = renderCost(turns.slice(6, 10));

  it('pins the fixture: the floor is four turns and 151 characters', () => {
    expect(budget).toBe(151);
  });

  it('drops a user turn and leaves two assistant turns adjacent', () => {
    const naive = naiveByTurn(turns, budget);
    const roles = naive.map((turn) => turn.role);
    expect(roles.slice(0, 2)).toEqual(['assistant', 'assistant']);
  });

  it('loses a turn boundary when that result is rendered', () => {
    const naive = naiveByTurn(turns, budget);
    const rendered = renderExample(naive, template);
    expect(rendered.merges.length).toBeGreaterThan(0);
    // Two answers to two different questions, now one answer with one header
    // and one end marker, and the question between them is gone.
    expect(rendered.text).toContain('answer number 3\n\nanswer number 4<|end|>');
  });

  it('renders fewer assistant headers than it has assistant turns', () => {
    const naive = naiveByTurn(turns, budget);
    const assistants = naive.filter((turn) => turn.role === 'assistant').length;
    const headers = renderExample(naive, template).text.split('<|assistant|>').length - 1;
    expect(headers).toBeLessThan(assistants);
  });

  it('produces an example that opens on an assistant turn', () => {
    expect(naiveByTurn(turns, budget)[0]?.role).toBe('assistant');
  });

  it('produces something this module refuses to accept as input', () => {
    expect(codeOf(() => fitExample(naiveByTurn(turns, budget), { budget, counter: chars }))).toBe(
      'ambiguousMerge',
    );
  });

  it('fits the same example without merging anything', () => {
    const fitted = fitExample(turns, { budget, counter: chars });
    expect(renderExample(fitted.turns, template).merges).toEqual([]);
    expect(fitted.turns.map((turn) => turn.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
    expect(fitted.keptIndexes).toEqual([6, 7, 8, 9]);
    expect(fitted.tokens).toBe(budget);
  });

  it('keeps every question that its answer replies to', () => {
    const fitted = fitExample(turns, { budget, counter: chars });
    for (let i = 0; i < fitted.turns.length; i += 1) {
      if (fitted.turns[i]?.role === 'assistant') expect(fitted.turns[i - 1]?.role).toBe('user');
    }
  });
});

describe('what charging the template once does', () => {
  const turns = supervise(conversation(6), [7, 9]);
  const budget = renderCost(turns.slice(6, 10));

  it('stops trimming while the rendered example is still far over budget', () => {
    const naive = naiveFlatOverhead(turns, budget, template.prefix.length);
    expect(renderCost(naive)).toBeGreaterThan(budget);
  });

  it('overruns by roughly the per-turn scaffolding times the turn count', () => {
    const naive = naiveFlatOverhead(turns, budget, template.prefix.length);
    const scaffoldingPerTurn = '<|user|>\n'.length + '<|end|>'.length;
    expect(renderCost(naive) - budget).toBeGreaterThan(scaffoldingPerTurn * naive.length);
  });

  it('stays inside the budget when the scaffolding is charged per turn', () => {
    expect(fitExample(turns, { budget, counter: chars }).tokens).toBeLessThanOrEqual(budget);
  });
});

describe('tryFitExample', () => {
  it('returns the result when the example fits', () => {
    const turns = supervise(conversation(3), [5]);
    const attempt = tryFitExample(turns, { budget: 10_000, counter: chars });
    expect(attempt.fits).toBe(true);
    if (attempt.fits) expect(attempt.result.turns).toHaveLength(6);
  });

  it('reports a value instead of throwing when the floor is too large', () => {
    const turns = supervise(conversation(3), [5]);
    const attempt = tryFitExample(turns, { budget: 30, counter: chars });
    expect(attempt.fits).toBe(false);
    if (!attempt.fits) {
      expect(attempt.budget).toBe(30);
      expect(attempt.required).toBeGreaterThan(30);
      expect(attempt.reason).toContain('smallest legal version');
    }
  });

  it('still throws on a malformed example, which is a bug rather than a data property', () => {
    expect(codeOf(() => tryFitExample([user('q'), user('q2')], { budget: 500, counter: chars }))).toBe(
      'ambiguousMerge',
    );
  });

  it('still throws on a bad option', () => {
    const turns = supervise(conversation(2), [3]);
    expect(codeOf(() => tryFitExample(turns, { budget: 0, counter: chars }))).toBe('badConfig');
  });

  it('still throws when nothing is marked supervised', () => {
    expect(codeOf(() => tryFitExample(conversation(2), { budget: 500, counter: chars }))).toBe(
      'noSupervisedTurn',
    );
  });
});

describe('templates other than the default', () => {
  it('charges a heavier template per turn and keeps fewer exchanges', () => {
    const turns = supervise(conversation(5), [9]);
    const heavy = {
      turnPrefix: { user: '<<<USER MESSAGE BEGINS>>>\n', assistant: '<<<ASSISTANT REPLY>>>\n' },
    };
    const budget = 400;
    const light = fitExample(turns, { budget, counter: chars });
    const dense = fitExample(turns, { budget, counter: chars, template: heavy });
    expect(dense.turns.length).toBeLessThan(light.turns.length);
  });

  it('returns the resolved template that produced the text', () => {
    const turns = supervise(conversation(2), [3]);
    const fitted = fitExample(turns, { budget: 10_000, counter: chars, template: { separator: '' } });
    expect(fitted.template.separator).toBe('');
    expect(fitted.text).toBe(renderExample(fitted.turns, fitted.template).text);
  });

  it('preserves unicode content byte for byte', () => {
    const emoji = String.fromCodePoint(0x1f680);
    const turns = [user('go?'), assistant(`launch ${emoji}`, true)];
    const fitted = fitExample(turns, { budget: 10_000, counter: chars });
    expect(fitted.text).toContain(`launch ${emoji}`);
    const range = fitted.supervised[0];
    expect(fitted.text.slice(range?.start ?? 0, range?.end ?? 0)).toBe(`launch ${emoji}<|end|>`);
  });
});
