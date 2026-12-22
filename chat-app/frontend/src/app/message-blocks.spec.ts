import { splitIntoBlocks } from './message-blocks';

describe('splitIntoBlocks', () => {
  it('splits text and fenced code, keeping the language', () => {
    const text =
      'A record is a type.\n\n```csharp\npublic record Point(int X, int Y);\n```\nUse it for data.';
    expect(splitIntoBlocks(text)).toEqual([
      { kind: 'text', content: 'A record is a type.', language: '' },
      { kind: 'code', content: 'public record Point(int X, int Y);', language: 'csharp' },
      { kind: 'text', content: 'Use it for data.', language: '' },
    ]);
  });

  it('shows an unfinished code block while the answer is still streaming', () => {
    expect(splitIntoBlocks('Here:\n```sql\nSELECT *')).toEqual([
      { kind: 'text', content: 'Here:', language: '' },
      { kind: 'code', content: 'SELECT *', language: 'sql' },
    ]);
  });

  it('keeps HTML from the model as plain text (Angular shows it as text, never runs it)', () => {
    expect(splitIntoBlocks('<script>alert(1)</script>')).toEqual([
      { kind: 'text', content: '<script>alert(1)</script>', language: '' },
    ]);
  });

  it('returns nothing for an empty answer', () => {
    expect(splitIntoBlocks('')).toEqual([]);
  });
});
