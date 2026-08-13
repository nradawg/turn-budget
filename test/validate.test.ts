import { describe, expect, it } from 'vitest';
import {
  findAdjacentSameRole,
  markSupervised,
  mergeAdjacentTurns,
  TurnBudgetError,
  validateExample,
  type Turn,
} from '../src/index.js';

const user = (content: string, supervised = false): Turn => ({ role: 'user', content, supervised });
const assistant = (content: string, supervised = false): Turn => ({
  role: 'assistant',
  content,
  supervised,
});
const system = (content: string): Turn => ({ role: 'system', content });

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    if (error instanceof TurnBudgetError) return error.code;
    return `unexpected:${String(error)}`;
  }
  return 'no-error';
}

describe('validateExample', () => {
  it('accepts a well formed example', () => {
    expect(() => validateExample([user('q'), assistant('a', true)])).not.toThrow();
  });

  it('accepts a leading system turn', () => {
    expect(() => validateExample([system('rules'), user('q'), assistant('a', true)])).not.toThrow();
  });

  it('refuses a non-array', () => {
    expect(codeOf(() => validateExample({ messages: [] } as unknown as Turn[]))).toBe('invalidExample');
  });

  it('refuses an empty example', () => {
    expect(codeOf(() => validateExample([]))).toBe('invalidExample');
  });

  it('refuses a turn that is not an object', () => {
    expect(codeOf(() => validateExample(['hello' as unknown as Turn]))).toBe('invalidExample');
  });

  it('refuses an unknown role', () => {
    const turns = [{ role: 'tool', content: 'x' } as unknown as Turn, assistant('a', true)];
    expect(codeOf(() => validateExample(turns))).toBe('invalidExample');
    expect(() => validateExample(turns)).toThrow(/"tool"/);
  });

  it('refuses non-string content', () => {
    const turns = [{ role: 'user', content: { text: 'x' } } as unknown as Turn];
    expect(() => validateExample(turns)).toThrow(/non-string content/);
  });

  it('refuses a non-boolean supervised flag', () => {
    const turns = [{ role: 'user', content: 'q', supervised: 1 } as unknown as Turn];
    expect(() => validateExample(turns)).toThrow(/non-boolean/);
  });

  it('refuses a supervised turn whose content is whitespace only', () => {
    expect(() => validateExample([user('q'), assistant('   \n ', true)])).toThrow(/empty target/);
  });

  it('refuses a system turn that is not first', () => {
    const turns = [user('q'), system('rules'), assistant('a', true)];
    expect(() => validateExample(turns)).toThrow(/only supported at index 0/);
  });

  it('refuses a supervised system turn', () => {
    const turns: Turn[] = [{ role: 'system', content: 'rules', supervised: true }, user('q'), assistant('a')];
    expect(() => validateExample(turns)).toThrow(/its own system prompt/);
  });

  it('refuses two adjacent user turns', () => {
    expect(codeOf(() => validateExample([user('a'), user('b'), assistant('c', true)]))).toBe(
      'ambiguousMerge',
    );
  });

  it('refuses two adjacent assistant turns', () => {
    expect(codeOf(() => validateExample([user('q'), assistant('a', true), assistant('b')]))).toBe(
      'ambiguousMerge',
    );
  });

  it('refuses two system turns, which would fold into one', () => {
    expect(codeOf(() => validateExample([system('a'), system('b'), user('q'), assistant('r', true)]))).toBe(
      'invalidExample',
    );
  });

  it('refuses an example that opens on an assistant turn', () => {
    expect(() => validateExample([assistant('a', true), user('q'), assistant('b')])).toThrow(
      /never shown/,
    );
  });

  it('refuses an example with nothing but a system turn', () => {
    expect(() => validateExample([system('rules')])).toThrow(/nothing else/);
  });

  it('refuses an example with no supervised turn', () => {
    expect(codeOf(() => validateExample([user('q'), assistant('a')]))).toBe('noSupervisedTurn');
  });

  it('names both recipes when refusing an unmarked example', () => {
    expect(() => validateExample([user('q'), assistant('a')])).toThrow(/last assistant turn/);
  });
});

describe('findAdjacentSameRole', () => {
  it('returns nothing for an alternating list', () => {
    expect(findAdjacentSameRole([user('a'), assistant('b'), user('c')])).toEqual([]);
  });

  it('reports every offending pair', () => {
    const turns = [user('a'), user('b'), assistant('c'), assistant('d')];
    expect(findAdjacentSameRole(turns)).toEqual([
      [0, 1],
      [2, 3],
    ]);
  });

  it('reports a run of three as two pairs', () => {
    expect(findAdjacentSameRole([user('a'), user('b'), user('c')])).toEqual([
      [0, 1],
      [1, 2],
    ]);
  });
});

describe('mergeAdjacentTurns', () => {
  it('folds a run into one turn with the joiner', () => {
    const merged = mergeAdjacentTurns([user('q'), assistant('a'), assistant('b')], '\n\n');
    expect(merged).toHaveLength(2);
    expect(merged[1]?.content).toBe('a\n\nb');
  });

  it('leaves an alternating list alone', () => {
    const turns = [user('q'), assistant('a')];
    expect(mergeAdjacentTurns(turns)).toEqual(turns);
  });

  it('does not mutate the input', () => {
    const turns = [user('q'), assistant('a'), assistant('b')];
    mergeAdjacentTurns(turns);
    expect(turns[1]?.content).toBe('a');
  });

  it('refuses to merge a supervised turn with an unsupervised one', () => {
    const turns = [user('q'), assistant('a', true), assistant('b', false)];
    expect(codeOf(() => mergeAdjacentTurns(turns))).toBe('ambiguousMerge');
    expect(() => mergeAdjacentTurns(turns)).toThrow(/only carry one flag/);
  });

  it('merges two supervised turns without complaint', () => {
    const merged = mergeAdjacentTurns([user('q'), assistant('a', true), assistant('b', true)]);
    expect(merged[1]?.supervised).toBe(true);
  });

  it('refuses a non-string joiner', () => {
    expect(codeOf(() => mergeAdjacentTurns([user('a')], 5 as unknown as string))).toBe('badConfig');
  });

  it('produces an example that validateExample accepts', () => {
    const merged = mergeAdjacentTurns([user('q'), assistant('a', true), assistant('b', true)]);
    expect(() => validateExample(merged)).not.toThrow();
  });
});

describe('markSupervised', () => {
  it('marks only the final assistant turn', () => {
    const marked = markSupervised([user('q1'), assistant('a1'), user('q2'), assistant('a2')], 'last-assistant');
    expect(marked.map((t) => t.supervised)).toEqual([false, false, false, true]);
  });

  it('marks every assistant turn', () => {
    const marked = markSupervised([user('q1'), assistant('a1'), user('q2'), assistant('a2')], 'all-assistant');
    expect(marked.map((t) => t.supervised)).toEqual([false, true, false, true]);
  });

  it('never marks the system turn', () => {
    const marked = markSupervised([system('rules'), user('q'), assistant('a')], 'all-assistant');
    expect(marked[0]?.supervised).toBe(false);
  });

  it('does not mutate the input', () => {
    const turns = [user('q'), assistant('a')];
    markSupervised(turns, 'all-assistant');
    expect(turns[1]?.supervised).toBe(false);
  });

  it('refuses an example with no assistant turn', () => {
    expect(codeOf(() => markSupervised([user('q')], 'all-assistant'))).toBe('invalidExample');
  });

  it('refuses an unknown recipe', () => {
    expect(codeOf(() => markSupervised([user('q'), assistant('a')], 'first' as 'all-assistant'))).toBe(
      'badConfig',
    );
  });
});
