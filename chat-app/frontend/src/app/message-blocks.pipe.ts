import { Pipe, PipeTransform } from '@angular/core';
import { MessageBlock, splitIntoBlocks } from './message-blocks';

/** A pure pipe runs again only when the text changes, not on every screen update. */
@Pipe({ name: 'messageBlocks' })
export class MessageBlocksPipe implements PipeTransform {
  transform(text: string): MessageBlock[] {
    return splitIntoBlocks(text);
  }
}
