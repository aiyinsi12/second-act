export interface StreamEvent { event: string; data: unknown }
export class SSEParser {
  private buffer = '';
  private event = 'message';
  private data: string[] = [];
  private dispatch(): StreamEvent[] {
    const data = this.data;
    const event = this.event;
    this.data = [];
    this.event = 'message';
    if (!data.length) return [];
    try { return [{event, data: JSON.parse(data.join('\n'))}]; }
    catch { throw new Error('服务返回了无效 JSON，已停止本次回复。'); }
  }
  private line(line: string): StreamEvent[] {
    if (!line) return this.dispatch();
    if (line.startsWith(':')) return [];
    const separator = line.indexOf(':');
    const name = separator < 0 ? line : line.slice(0, separator);
    let value = separator < 0 ? '' : line.slice(separator + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (name === 'event') this.event = value;
    if (name === 'data') this.data.push(value);
    return [];
  }
  push(chunk: string): StreamEvent[] {
    this.buffer += chunk;
    const events: StreamEvent[] = [];
    for (;;) {
      const match = /\r\n|\r|\n/.exec(this.buffer);
      if (!match || (match[0] === '\r' && match.index === this.buffer.length - 1)) break;
      const line = this.buffer.slice(0, match.index);
      this.buffer = this.buffer.slice(match.index + match[0].length);
      events.push(...this.line(line));
    }
    return events;
  }
  finish(): StreamEvent[] {
    const events = this.push('\n');
    if (this.buffer) {events.push(...this.line(this.buffer)); this.buffer='';}
    events.push(...this.dispatch());
    return events;
  }
}
