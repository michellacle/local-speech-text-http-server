// Throwaway baseline: measure raw host eSpeak against Kokoro's actual frontend.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const voices = { a: 'en-us', b: 'en-gb', e: 'es', f: 'fr-fr', h: 'hi',
  i: 'it', j: 'ja', p: 'pt-br', z: 'cmn' };
const [mode, asset] = process.argv.slice(2);
const vocab = JSON.parse(readFileSync(asset, 'utf8')).model.vocab;
const phonemes = (lang, text) => execFileSync('espeak-ng',
  ['-q', '--ipa', '-v', voices[lang], '--stdin'], { input: text, encoding: 'utf8' })
  .trim().replace(/\(\w[\w-]*\)/gu, '').replace(/\s+/gu, ' ');
const unknown = ps => [...new Set([...ps].filter(c => !Object.hasOwn(vocab, c)))];

if (mode === 'demo') {
  // Hand-supplied Kokoro phonemes: GPU result is independent of G2P.
  const ps = 'həlˈO wˈɜɹld.';
  if (unknown(ps).length) throw new Error('Invalid demo phonemes');
  console.log([...ps].map(c => vocab[c]).join(' '));
} else if (mode === 'compare') {
  const cases = JSON.parse(readFileSync(new URL('./cases.json', import.meta.url)));
  const reference = JSON.parse(readFileSync(0, 'utf8'));
  for (const { id, lang, text } of cases) {
    const candidate = [phonemes(lang, text)];
    const ref = reference[id];
    const verdict = !Array.isArray(ref) ? 'reference unavailable'
      : JSON.stringify(ref) === JSON.stringify(candidate) ? 'exact' : 'different';
    console.log(JSON.stringify({ id, verdict, candidate, ref, outOfVocab: unknown(candidate[0]) }));
  }
} else {
  throw new Error('use demo or compare with tokenizer.json');
}
