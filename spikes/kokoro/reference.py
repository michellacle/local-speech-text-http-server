"""Offline-only frontend replay; no weights, audio inference, or GPU."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

cases = json.loads(Path(__file__).with_name("cases.json").read_text())
reference = {}
if len(sys.argv) == 4 and sys.argv[1] == "--host-espeak":
    # Diagnostic only: compare Misaki's wrapper using the same native eSpeak as
    # the candidate; this does not exercise KPipeline or the bundled eSpeak.
    sys.modules["espeakng_loader"] = SimpleNamespace(
        get_library_path=lambda: sys.argv[2], get_data_path=lambda: sys.argv[3]
    )
    from misaki.espeak import EspeakG2P

    langs = {"e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br"}
    for case in cases:
        lang = langs.get(case["lang"])
        reference[case["id"]] = [EspeakG2P(lang)(case["text"])[0]] if lang else "not an EspeakG2P language"
else:
    try:
        from kokoro import KPipeline
    except ImportError as exc:
        reference = {c["id"]: f"{type(exc).__name__}: {exc}" for c in cases}
    else:
        for case in cases:
            try:
                pipeline = KPipeline(lang_code=case["lang"], repo_id="hexgrad/Kokoro-82M", model=False)
                reference[case["id"]] = [result.phonemes for result in pipeline(case["text"])]
            except (ImportError, OSError, RuntimeError) as exc:
                reference[case["id"]] = f"{type(exc).__name__}: {exc}"
print(json.dumps(reference, ensure_ascii=False))
