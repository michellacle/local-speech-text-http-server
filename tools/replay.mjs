import { isDeepStrictEqual } from 'node:util';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';

function silenceWav() {
  const rate = 16_000;
  const wav = Buffer.alloc(44 + rate * 2);
  wav.write('RIFF');
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(rate * 2, 40);
  return wav;
}

function uploadRequest(wav, filename, language = null) {
  const boundary = 'tts-sst-replay-audio';
  return {
    path: '/v1/audio/transcriptions',
    method: 'POST',
    headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
    body: Buffer.concat([
      ...(language ? [Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n${language}\r\n`)] : []),
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: audio/wav\r\n\r\n`),
      wav,
      Buffer.from(`\r\n--${boundary}--\r\n`),
    ]),
  };
}

const requests = {
  models: { path: '/v1/models' },
  voices: { path: '/v1/audio/voices' },
  'stt-silence': uploadRequest(silenceWav(), 'silence.wav'),
  'tts-wav': {
    path: '/v1/audio/speech',
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ input: 'The quick brown fox jumps over the lazy dog.', response_format: 'wav' }),
  },
  'tts-blank': {
    path: '/v1/audio/speech',
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ input: ' ' }),
  },
};

function wavInfo(data) {
  if (data.length < 12 || data.toString('ascii', 0, 4) !== 'RIFF' || data.toString('ascii', 8, 12) !== 'WAVE') {
    return null;
  }
  let format;
  let dataBytes;
  for (let offset = 12; offset + 8 <= data.length;) {
    const id = data.toString('ascii', offset, offset + 4);
    const size = data.readUInt32LE(offset + 4);
    const start = offset + 8;
    if (start + size > data.length) return null;
    if (id === 'fmt ' && size >= 16) {
      format = {
        encoding: data.readUInt16LE(start),
        channels: data.readUInt16LE(start + 2),
        sampleRate: data.readUInt32LE(start + 4),
        bitsPerSample: data.readUInt16LE(start + 14),
      };
    }
    if (id === 'data') dataBytes = size;
    offset = start + size + (size % 2);
  }
  if (!format || !dataBytes) return null;
  return { ...format, dataBytes };
}

function check(id, response) {
  const status = id === 'tts-blank' ? 400 : 200;
  if (response.status !== status) return [`expected HTTP ${status}, got ${response.status}`];
  if (id === 'tts-wav') {
    const wav = response.wav;
    if (response.contentType !== 'audio/wav' ||
        response.disposition !== 'inline; filename="speech.wav"' ||
        !wav || wav.encoding !== 1 || wav.channels !== 1 || wav.sampleRate !== 24_000 ||
        wav.bitsPerSample !== 16 || wav.dataBytes % 2 !== 0) {
      return ['expected a nonempty 24 kHz mono PCM16 WAV attachment'];
    }
    return [];
  }
  if (id === 'tts-blank' && response.json?.detail !== 'Input text must not be empty.') {
    return ['expected the blank-input error'];
  }
  if (id === 'stt-silence' && response.json?.text !== '') return ['expected an empty transcript for silence'];
  if (id === 'stt-speech' && typeof response.json?.text !== 'string') return ['expected a text transcript'];
  if (id === 'models' && (response.json?.object !== 'list' || !Array.isArray(response.json?.data))) {
    return ['expected a model discovery list'];
  }
  if (id === 'voices' && (typeof response.json?.openai_mapped?.alloy !== 'string' ||
      !Array.isArray(response.json?.kokoro_voices) || !response.json.kokoro_voices.length)) {
    return ['expected voice aliases and a voice list'];
  }
  return [];
}

function transcriptMetrics(reference, candidate, language) {
  const segmenter = new Intl.Segmenter(language === 'auto' ? 'und' : language, { granularity: 'word' });
  const words = text => {
    const result = [];
    for (const { segment, isWordLike } of segmenter.segment(text.normalize('NFC').toLowerCase())) {
      if (isWordLike) result.push(segment);
      if (result.length > 4096) return null;
    }
    return result;
  };
  const expected = words(reference);
  const actual = words(candidate);
  if (!expected || !actual) return { skipped: 'word comparison exceeds 4096 words' };
  let previous = Array.from({ length: actual.length + 1 }, (_, i) => i);
  let row = Array(actual.length + 1);
  for (let i = 0; i < expected.length; i++) {
    row[0] = i + 1;
    for (let j = 0; j < actual.length; j++) {
      row[j + 1] = Math.min(row[j] + 1, previous[j + 1] + 1,
        previous[j] + Number(expected[i] !== actual[j]));
    }
    [row, previous] = [previous, row];
  }
  const wordEdits = previous[actual.length];
  return {
    referenceWords: expected.length,
    wordEdits,
    relativeWordErrorRate: expected.length ? wordEdits / expected.length : null,
  };
}

async function main() {
  const [baseline, candidate, ...options] = process.argv.slice(2);
  const mode = ['--capture', '--compare'].includes(baseline) ? baseline : null;
  const snapshot = mode ? options[0] : null;
  const args = mode ? options.slice(1) : options;
  const language = args.length === 4 && args[2] === '--stt-language' ? args[3] : 'en';
  const speechFile = args[0] === '--stt-wav' &&
    (args.length === 2 || (args.length === 4 && args[2] === '--stt-language' &&
      /^(?:auto|[a-z]{2,3})$/.test(language))) ? args[1] : null;
  const synthesisFile = args[0] === '--tts-json' && args.length === 2 ? args[1] : null;
  if (!baseline || !candidate || (mode && !snapshot) || (!speechFile && !synthesisFile && args.length &&
      (args.length !== 2 || args[0] !== '--case' || !Object.hasOwn(requests, args[1])))) {
    throw new Error(`Usage: node tools/replay.mjs BASELINE_URL CANDIDATE_URL [selection]\n       node tools/replay.mjs --capture URL SNAPSHOT [selection]\n       node tools/replay.mjs --compare URL SNAPSHOT [selection]\nSelection: --case ${Object.keys(requests).join('|')} | --stt-wav FILE [--stt-language CODE|auto] | --tts-json FILE`);
  }
  async function send(base, { path, ...init }) {
    // Long STT allows 30 s for upload, 15 s for decode, and 120 s for inference.
    const deadline = speechFile ? 180_000 : synthesisFile ? 40_000 : 30_000;
    const response = await fetch(new URL(path, base), { ...init, signal: AbortSignal.timeout(deadline) });
    const contentType = response.headers.get('content-type');
    const type = contentType?.split(';')[0];
    return {
      status: response.status,
      contentType,
      disposition: response.headers.get('content-disposition'),
      ...(type === 'application/json' ? { json: await response.json() } :
        type === 'audio/wav' ? { wav: wavInfo(Buffer.from(await response.arrayBuffer())) } :
          { body: await response.text() }),
    };
  }
  const cases = [];
  let selected = requests;
  if (synthesisFile) {
    const body = await readFile(synthesisFile, 'utf8');
    const fixture = JSON.parse(body);
    if (typeof fixture?.input !== 'string' || !fixture.input.trim() || fixture.response_format !== 'wav') {
      throw new Error('TTS fixture must specify nonempty input and response_format "wav"');
    }
    selected = { 'tts-wav': { ...requests['tts-wav'], body } };
  } else if (speechFile) {
    selected = { 'stt-speech': uploadRequest(await readFile(speechFile), 'fixture.wav', language === 'auto' ? null : language) };
  } else if (args.length) {
    selected = { [args[1]]: requests[args[1]] };
  }
  const fingerprint = request => createHash('sha256')
    .update(JSON.stringify([request.path, request.method ?? 'GET', request.headers ?? {}]))
    .update(request.body ?? '').digest('hex');
  if (mode === '--capture') {
    const entries = {};
    for (const [id, request] of Object.entries(selected)) {
      const response = await send(candidate, request);
      const failures = check(id, response);
      if (failures.length) throw new Error(`${id}: ${failures.join('; ')}`);
      entries[id] = { fingerprint: fingerprint(request), response };
    }
    await writeFile(snapshot, JSON.stringify(entries, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    return;
  }
  const captured = mode === '--compare' ? JSON.parse(await readFile(snapshot, 'utf8')) : null;
  if (mode === '--compare') {
    for (const [id, request] of Object.entries(selected)) {
      if (captured?.[id]?.fingerprint !== fingerprint(request)) {
        throw new Error(`Snapshot request mismatch: ${id}`);
      }
    }
  }
  for (const [id, request] of Object.entries(selected)) {
    const reference = captured ? captured[id].response : await send(baseline, request);
    const port = await send(candidate, request);
    const differences = ['status', 'contentType', 'disposition', 'json', 'body']
      .filter(key => !isDeepStrictEqual(reference[key], port[key]));
    const failures = [
      ...check(id, reference).map(message => `reference: ${message}`),
      ...check(id, port).map(message => `candidate: ${message}`),
    ];
    const wavDuration = wav => wav.dataBytes / (wav.sampleRate * wav.channels * (wav.bitsPerSample / 8));
    const metrics = failures.length ? undefined : id === 'tts-wav' ? {
      referenceDurationSeconds: wavDuration(reference.wav),
      candidateDurationSeconds: wavDuration(port.wav),
      durationDeltaSeconds: Number((wavDuration(port.wav) - wavDuration(reference.wav)).toFixed(6)),
    } : id === 'stt-speech' || id === 'stt-silence'
      ? transcriptMetrics(reference.json.text, port.json.text, language) : undefined;
    cases.push({ id, reference, candidate: port, differences, failures, metrics });
  }
  console.log(JSON.stringify({ cases }, null, 2));
  process.exitCode = cases.some(({ differences, failures }) => differences.length || failures.length) ? 1 : 0;
}

main().catch(error => {
  console.error(error);
  process.exitCode = 2;
});
