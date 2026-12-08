import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, rm, rmdir, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

async function http(t, handler) {
  const server = createServer(handler);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  return `http://127.0.0.1:${server.address().port}`;
}

function models(t, id) {
  return http(t, (req, res) => {
    assert.equal(req.url, '/v1/models');
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ object: 'list', data: [{ id }] }));
  });
}

function replay(baseline, candidate, id) {
  return runReplay(baseline, candidate, '--case', id);
}

function runReplay(...args) {
  return new Promise(resolve => {
    execFile(process.execPath, ['tools/replay.mjs', ...args],
      (error, stdout, stderr) => resolve({ error, stdout, stderr }));
  });
}

test('snapshot comparison rejects a missing case before sending any request', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'tts-replay-'));
  const snapshot = join(dir, 'baseline.json');
  t.after(async () => {
    await rm(snapshot, { force: true });
    await rmdir(dir);
  });
  const baseline = await models(t, 'kokoro');
  const capture = await runReplay('--capture', baseline, snapshot, '--case', 'models');
  assert.equal(capture.error, null, capture.stderr);
  let requests = 0;
  const candidate = await http(t, (_req, res) => {
    ++requests;
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('{"object":"list","data":[{"id":"kokoro"}]}');
  });
  const compare = await runReplay('--compare', candidate, snapshot, '--case', 'models');
  assert.equal(compare.error, null, compare.stderr);
  assert.equal(requests, 1);

  const mismatch = await runReplay('--compare', candidate, snapshot);
  assert.equal(mismatch.error?.code, 2);
  assert.match(mismatch.stderr, /Snapshot request mismatch: voices/);
  assert.equal(requests, 1);
});

test('replay reports semantic JSON differences and exits unsuccessfully', async t => {
  const baseline = await models(t, 'kokoro');
  const candidate = await models(t, 'different');
  const result = await replay(baseline, candidate, 'models');
  assert.equal(result.error?.code, 1);
  assert.equal(result.stderr, '');
  const report = JSON.parse(result.stdout);
  assert.deepEqual(report.cases[0].differences, ['json']);
});

test('transcription sends the same WAV upload to each service', async t => {
  const requests = [];
  function transcription(t) {
    return http(t, async (req, res) => {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      requests.push({ path: req.url, method: req.method, type: req.headers['content-type'], body: Buffer.concat(chunks) });
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"text":""}');
    });
  }
  const result = await replay(await transcription(t), await transcription(t), 'stt-silence');
  assert.equal(result.error, null, result.stderr);
  assert.equal(requests.length, 2);
  assert.deepEqual(requests[0], requests[1]);
  assert.equal(requests[0].path, '/v1/audio/transcriptions');
  assert.equal(requests[0].method, 'POST');
  assert.match(requests[0].type, /^multipart\/form-data; boundary=/);
  assert.ok(requests[0].body.includes('filename="silence.wav"'));
  assert.ok(requests[0].body.includes('RIFF'));
});

test('snapshot replay preserves an explicit transcription language and rejects a different one', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'tts-replay-'));
  const wav = join(dir, 'speech.wav');
  const snapshot = join(dir, 'baseline.json');
  t.after(async () => {
    await rm(wav, { force: true });
    await rm(snapshot, { force: true });
    await rmdir(dir);
  });
  await writeFile(wav, Buffer.from('524946462600000057415645666d74201000000001000100c05d000080bb00000200100064617461020000000000', 'hex'));
  const uploads = [];
  function transcription() {
    return http(t, async (req, res) => {
      assert.equal(req.url, '/v1/audio/transcriptions');
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      uploads.push(Buffer.concat(chunks));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"text":"Buenos días."}');
    });
  }
  const reference = await transcription();
  const candidate = await transcription();
  const selection = ['--stt-wav', wav, '--stt-language'];
  const capture = await runReplay('--capture', reference, snapshot, ...selection, 'es');
  assert.equal(capture.error, null, capture.stderr);
  const compare = await runReplay('--compare', candidate, snapshot, ...selection, 'es');
  assert.equal(compare.error, null, compare.stderr);
  assert.equal(uploads.length, 2);
  assert.deepEqual(uploads[0], uploads[1]);
  assert.match(uploads[1].toString(), /name="language"\r\n\r\nes\r\n/);
  const mismatch = await runReplay('--compare', candidate, snapshot, ...selection, 'auto');
  assert.equal(mismatch.error?.code, 2);
  assert.match(mismatch.stderr, /Snapshot request mismatch: stt-speech/);
  assert.equal(uploads.length, 2);
});

test('transcription shows punctuation drift without counting it as a word error', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'tts-replay-'));
  const fixture = join(dir, 'speech.wav');
  t.after(async () => {
    await rm(fixture, { force: true });
    await rmdir(dir);
  });
  await writeFile(fixture, Buffer.from('524946462600000057415645666d74201000000001000100c05d000080bb00000200100064617461020000000000', 'hex'));
  const service = text => http(t, (req, res) => {
    assert.equal(req.url, '/v1/audio/transcriptions');
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ text }));
  });
  const baseline = await service('Buenos días, la estación.');
  const candidate = await service('Buenos días. La estación.');
  const result = await runReplay(baseline, candidate, '--stt-wav', fixture, '--stt-language', 'es');
  assert.equal(result.error?.code, 1);
  const [entry] = JSON.parse(result.stdout).cases;
  assert.deepEqual(entry.differences, ['json']);
  assert.deepEqual(entry.metrics, { referenceWords: 4, wordEdits: 0, relativeWordErrorRate: 0 });
});

test('identical server failures do not pass a synthesis smoke test', async t => {
  const server = await http(t, (req, res) => {
    assert.equal(req.url, '/v1/audio/speech');
    res.writeHead(500, { 'Content-Type': 'application/json' });
    res.end('{"detail":"GPU unavailable"}');
  });
  const result = await replay(server, server, 'tts-wav');
  assert.equal(result.error?.code, 1);
  assert.equal(result.stderr, '');
  const [entry] = JSON.parse(result.stdout).cases;
  assert.deepEqual(entry.differences, []);
  assert.ok(entry.failures.includes('reference: expected HTTP 200, got 500'));
  assert.ok(entry.failures.includes('candidate: expected HTTP 200, got 500'));
});

test('synthesis compares the WAV response contract without requiring identical samples', async t => {
  const wav = Buffer.from('524946462600000057415645666d74201000000001000100c05d000080bb00000200100064617461020000000000', 'hex');
  function speech(sample) {
    const audio = Buffer.from(wav);
    audio.writeInt16LE(sample, 44);
    return http(t, async (req, res) => {
      assert.equal(req.url, '/v1/audio/speech');
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      assert.equal(JSON.parse(Buffer.concat(chunks)).response_format, 'wav');
      res.writeHead(200, { 'Content-Type': 'audio/wav', 'Content-Disposition': 'inline; filename="speech.wav"' });
      res.end(audio);
    });
  }
  const result = await replay(await speech(123), await speech(321), 'tts-wav');
  assert.equal(result.error, null, result.stderr);
  const [entry] = JSON.parse(result.stdout).cases;
  assert.equal(entry.reference.wav.sampleRate, 24_000);
  assert.deepEqual(entry.failures, []);
});

test('synthesis replays a custom voice request and rejects a changed fixture', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'tts-replay-'));
  const fixture = join(dir, 'speech.json');
  const snapshot = join(dir, 'baseline.json');
  t.after(async () => {
    await rm(fixture, { force: true });
    await rm(snapshot, { force: true });
    await rmdir(dir);
  });
  const body = JSON.stringify({ input: 'Bonjour !', voice: 'ff_siwis', response_format: 'wav' });
  await writeFile(fixture, body);
  const uploads = [];
  const wav = Buffer.from('524946462600000057415645666d74201000000001000100c05d000080bb00000200100064617461020000000000', 'hex');
  const service = await http(t, async (req, res) => {
    assert.equal(req.url, '/v1/audio/speech');
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    uploads.push(Buffer.concat(chunks).toString());
    res.writeHead(200, { 'Content-Type': 'audio/wav', 'Content-Disposition': 'inline; filename="speech.wav"' });
    res.end(wav);
  });
  const selection = ['--tts-json', fixture];
  const capture = await runReplay('--capture', service, snapshot, ...selection);
  assert.equal(capture.error, null, capture.stderr);
  const compare = await runReplay('--compare', service, snapshot, ...selection);
  assert.equal(compare.error, null, compare.stderr);
  assert.deepEqual(uploads, [body, body]);
  await writeFile(fixture, body.replace('ff_siwis', 'if_sara'));
  const mismatch = await runReplay('--compare', service, snapshot, ...selection);
  assert.equal(mismatch.error?.code, 2);
  assert.match(mismatch.stderr, /Snapshot request mismatch: tts-wav/);
  assert.equal(uploads.length, 2);
});
