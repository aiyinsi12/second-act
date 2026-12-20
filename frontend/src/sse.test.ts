import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SSEParser } from './sse';

test('buffers fragmented events and handles CRLF split across chunks', () => {
  const parser = new SSEParser();
  assert.deepEqual(parser.push('event: delta\r'), []);
  assert.deepEqual(parser.push('\ndata: {"text":"你'), []);
  assert.deepEqual(parser.push('好"}\r\n\r'), []);
  assert.deepEqual(parser.push('\nevent: done\ndata: {"status":"complete"}\n\n'), [
    { event: 'delta', data: { text: '你好' } },
    { event: 'done', data: { status: 'complete' } },
  ]);
});

test('ignores keepalive comments and joins multiline JSON data', () => {
  const parser = new SSEParser();
  assert.deepEqual(parser.push(': keepalive\n\nevent: sources\ndata: {"items":\ndata: []}\n\n'), [{ event: 'sources', data: { items: [] } }]);
});

test('a final incomplete event is decoded at EOF, malformed data is rejected', () => {
  const parser = new SSEParser();
  parser.push('event: error\ndata: {"message":"连接中断"}');
  assert.deepEqual(parser.finish(), [{ event: 'error', data: { message: '连接中断' } }]);
  assert.throws(() => new SSEParser().push('event: delta\ndata: not-json\n\n'), /JSON/);
});
