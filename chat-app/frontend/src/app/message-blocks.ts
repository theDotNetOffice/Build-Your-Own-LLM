/**
 * Splits an answer into plain text and code blocks, so code can be shown in a box with its language.
 *
 * Why our own small function and not a Markdown library with [innerHTML]? The text comes from a
 * model, and a model can be tricked into writing HTML or a <script>. Angular's {{ }} always shows
 * text as text, so nothing the model writes can run in the page. We only need the ``` fences.
 *
 * It works on half-finished answers too: while tokens stream in, an opened fence with no closing
 * ``` yet is already shown as a code block.
 */
export interface MessageBlock {
  kind: 'text' | 'code';
  content: string;
  language: string; // for code: the word after ```, for example "csharp"; '' if none
}

const FENCE = /^```\s*([\w#+.-]*)\s*$/;

export function splitIntoBlocks(text: string): MessageBlock[] {
  const blocks: MessageBlock[] = [];
  let current: MessageBlock = { kind: 'text', content: '', language: '' };
  const finish = () => {
    const content =
      current.kind === 'text' ? current.content.trim() : current.content.replace(/\n$/, '');
    if (content) blocks.push({ ...current, content });
  };

  for (const line of text.split('\n')) {
    const fence = line.trim().match(FENCE);
    if (fence) {
      finish();
      current =
        current.kind === 'text'
          ? { kind: 'code', content: '', language: fence[1] } // opening fence
          : { kind: 'text', content: '', language: '' }; // closing fence
      continue;
    }
    current.content += line + '\n';
  }
  finish();
  return blocks;
}
