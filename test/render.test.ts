import { describe, expect, it } from 'vitest';
import {
  additiveCost,
  countText,
  DEFAULT_TEMPLATE,
  estimateTokens,
  measureScaffold,
  renderExample,
  resolveTemplate,
  TurnBudgetError,
  type TokenCounter,
  type Turn,
} from '../src/index.js';

const chars: TokenCounter = (text) => text.length;

const user = (content: string, supervised = false): Turn => ({ role: 'user', content, supervised });
const assistant = (content: string, supervised = false): Turn => ({
  role: 'assistant',
  content,
  supervised,
});

describe('renderExample', () => {
  it('emits the prefix, a header and an end marker for every turn, and a separator between them', () => {
    const t = resolveTemplate();
    const { text } = renderExample([user('hi'), assistant('hello')], t);
    expect(text).toBe('<|begin|>\n<|user|>\nhi<|end|>\n<|assistant|>\nhello<|end|>');
  });

  it('does not emit a separator before the first turn', () => {
    const t = resolveTemplate({ separator: '###' });
    const { text } = renderExample([user('hi')], t);
    expect(text.startsWith('<|begin|>\n<|user|>')).toBe(true);
    expect(text.includes('###')).toBe(false);
  });

  it('charges the separator once per gap, not once per example', () => {
    const t = resolveTemplate({ separator: '###' });
    const three = renderExample([user('a'), assistant('b'), user('c')], t).text;
    expect(three.split('###')).toHaveLength(3);
  });

  it('starts a supervised range at the content, so the header is not a target', () => {
    const t = resolveTemplate();
    const { text, supervised } = renderExample([user('q'), assistant('a', true)], t);
    const range = supervised[0];
    expect(range).toBeDefined();
    expect(text.slice(range?.start ?? 0)).not.toContain('<|assistant|>');
  });

  it('ends a supervised range after the end marker, so the model learns to stop', () => {
    const t = resolveTemplate();
    const { text, supervised } = renderExample([user('q'), assistant('answer', true)], t);
    const range = supervised[0];
    expect(text.slice(range?.start ?? 0, range?.end ?? 0)).toBe('answer<|end|>');
  });

  it('reports one range per supervised turn and none for the rest', () => {
    const t = resolveTemplate();
    const { supervised } = renderExample(
      [user('q1'), assistant('a1', true), user('q2'), assistant('a2')],
      t,
    );
    expect(supervised).toHaveLength(1);
    expect(supervised[0]?.turn).toBe(1);
  });

  it('reports no merges for an alternating list', () => {
    const t = resolveTemplate();
    const { merges } = renderExample([user('q1'), assistant('a1'), user('q2'), assistant('a2')], t);
    expect(merges).toEqual([]);
  });

  it('folds two adjacent assistant turns into a single rendered turn', () => {
    const t = resolveTemplate();
    const { text, merges } = renderExample([user('q'), assistant('Paris.'), assistant('Madrid.')], t);
    expect(merges).toEqual([2]);
    expect(text.split('<|assistant|>')).toHaveLength(2);
    expect(text).toContain('Paris.\n\nMadrid.<|end|>');
  });

  it('leaves a folded turn without an end marker in its supervised range', () => {
    const t = resolveTemplate();
    const { text, supervised } = renderExample([user('q'), assistant('first', true), assistant('second')], t);
    const range = supervised[0];
    expect(text.slice(range?.start ?? 0, range?.end ?? 0)).toBe('first');
  });

  it('keeps both headers when the renderer does not merge', () => {
    const t = resolveTemplate({ mergeAdjacentSameRole: false });
    const { text, merges } = renderExample([user('q'), assistant('a'), assistant('b')], t);
    expect(merges).toEqual([]);
    expect(text.split('<|assistant|>')).toHaveLength(3);
  });

  it('uses the merge joiner the caller configured', () => {
    const t = resolveTemplate({ mergeJoiner: ' | ' });
    const { text } = renderExample([user('q'), assistant('a'), assistant('b')], t);
    expect(text).toContain('a | b');
  });

  it('preserves surrogate pairs in content exactly', () => {
    const t = resolveTemplate();
    const emoji = String.fromCodePoint(0x1f600);
    const { text, supervised } = renderExample([user('q'), assistant(emoji, true)], t);
    const range = supervised[0];
    expect(text.slice(range?.start ?? 0, (range?.end ?? 0) - '<|end|>'.length)).toBe(emoji);
  });
});

describe('resolveTemplate', () => {
  it('fills every field from the defaults', () => {
    expect(resolveTemplate()).toEqual(DEFAULT_TEMPLATE);
  });

  it('overrides one role without disturbing the others', () => {
    const t = resolveTemplate({ turnPrefix: { user: 'U: ' } });
    expect(t.turnPrefix.user).toBe('U: ');
    expect(t.turnPrefix.assistant).toBe(DEFAULT_TEMPLATE.turnPrefix.assistant);
  });

  it('does not mutate DEFAULT_TEMPLATE', () => {
    resolveTemplate({ turnPrefix: { user: 'U: ' } });
    expect(DEFAULT_TEMPLATE.turnPrefix.user).toBe('<|user|>\n');
  });

  it('refuses a non-string template field', () => {
    expect(() => resolveTemplate({ separator: 7 as unknown as string })).toThrow(TurnBudgetError);
    try {
      resolveTemplate({ separator: 7 as unknown as string });
    } catch (error) {
      expect((error as TurnBudgetError).code).toBe('badConfig');
      expect((error as TurnBudgetError).message).toContain('separator');
    }
  });

  it('refuses a non-string role scaffold', () => {
    expect(() => resolveTemplate({ turnSuffix: { assistant: null as unknown as string } })).toThrow(
      /turnSuffix\.assistant/,
    );
  });

  it('refuses a non-boolean mergeAdjacentSameRole', () => {
    expect(() =>
      resolveTemplate({ mergeAdjacentSameRole: 'yes' as unknown as boolean }),
    ).toThrow(/mergeAdjacentSameRole/);
  });

  it('refuses a non-object template option', () => {
    expect(() => resolveTemplate('chatml' as unknown as Record<string, never>)).toThrow(
      /must be an object/,
    );
  });
});

describe('cost accounting', () => {
  it('measures each role scaffold separately', () => {
    const scaffold = measureScaffold(resolveTemplate(), chars);
    expect(scaffold.turnPrefix.user).toBe('<|user|>\n'.length);
    expect(scaffold.turnSuffix.assistant).toBe('<|end|>'.length);
    expect(scaffold.separator).toBe(1);
  });

  it('charges the per-turn scaffolding once per turn', () => {
    const t = resolveTemplate();
    const scaffold = measureScaffold(t, chars);
    const one = additiveCost([user('a')], scaffold, (turn) => turn.content.length);
    const two = additiveCost([user('a'), assistant('b')], scaffold, (turn) => turn.content.length);
    // The second turn costs its own header, its own end marker, one
    // separator, and its content. A model that charges the template once
    // would report a difference of 1.
    expect(two - one).toBe('<|assistant|>\n'.length + '<|end|>'.length + 1 + 1);
  });

  it('agrees with the real render for an additive counter', () => {
    const t = resolveTemplate();
    const scaffold = measureScaffold(t, chars);
    const turns = [user('question one'), assistant('answer one'), user('two'), assistant('a2')];
    const estimate = additiveCost(turns, scaffold, (turn) => turn.content.length);
    expect(estimate).toBe(renderExample(turns, t).text.length);
  });
});

describe('countText', () => {
  it('refuses NaN, because every comparison against it is false', () => {
    expect(() => countText(() => Number.NaN, 'x')).toThrow(TurnBudgetError);
    try {
      countText(() => Number.NaN, 'x');
    } catch (error) {
      expect((error as TurnBudgetError).code).toBe('counterFault');
    }
  });

  it('refuses a negative count', () => {
    expect(() => countText(() => -1, 'x')).toThrow(/non-negative integer/);
  });

  it('refuses a fractional count', () => {
    expect(() => countText(() => 1.5, 'x')).toThrow(/non-negative integer/);
  });

  it('refuses a non-number count', () => {
    expect(() => countText(() => '4' as unknown as number, 'x')).toThrow(TurnBudgetError);
  });

  it('accepts zero for the empty string', () => {
    expect(countText(chars, '')).toBe(0);
  });
});

describe('estimateTokens', () => {
  it('divides the character count by four and rounds up', () => {
    expect(estimateTokens('abcde')).toBe(2);
    expect(estimateTokens('')).toBe(0);
  });
});
