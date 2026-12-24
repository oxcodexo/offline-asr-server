# Speech fixture provenance

These small 16 kHz mono PCM WAV fixtures are bundled with the repository and
offline deployment bundle so the GPU smoke and load scripts can exercise every
supported model family without third-party recordings or network access.

## License and provenance

- The test sentences below were authored for this repository and are
  distributed with the repository under its MIT license (`LICENSE`).
- The audio was synthesized locally by running eSpeak NG 1.52.0 (GPL-3.0-or-later,
  `https://github.com/espeak-ng/espeak-ng`). eSpeak NG is a build/test-time tool
  only; it is not included in the repository, images, or bundle. The generated
  speech is original synthetic output for this project and contains no
  third-party recording or voice sample.
- Each synthesized 22.050 kHz mono WAV was resampled and converted to 16 kHz,
  16-bit mono PCM with FFmpeg (`pcm_s16le`).
- No model weights, secrets, or runtime state are included in these files.

## Fixtures

These fixtures cover English, French, and Arabic/Darija model families.

| File | Languages | Voice / speed | Text |
| --- | --- | --- | --- |
| `en.wav` | `en` | `en-us`, 150 wpm | `Hello, this is a short speech recognition test.` |
| `fr.wav` | `fr` | `fr-fr`, 150 wpm | `Bonjour, ceci est un petit test de reconnaissance de la parole.` |
| `ar.wav` | `ar`, `ary` | `ar`, 150 wpm | `السلام عليكم، هذا اختبار قصير.` |

`ar.wav` is Modern Standard Arabic generated with eSpeak NG's `ar` voice. It is
declared compatible with both `ar` and `ary`: the bundled Arabic/Darija model
families accept Arabic speech, and this short utterance is used as their
smoke/load fixture. For dialect-specific evaluation, pass a per-model fixture
override such as `--fixture fihria-asr-0.6b=ary:/path/to/darija.wav` (see
`docs/deployment.md`).

## Generation commands

The fixtures can be reproduced on a connected machine with eSpeak NG and
FFmpeg installed:

```sh
espeak-ng -v en-us -s 150 -w /tmp/en-source.wav "Hello, this is a short speech recognition test."
espeak-ng -v fr-fr -s 150 -w /tmp/fr-source.wav "Bonjour, ceci est un petit test de reconnaissance de la parole."
espeak-ng -v ar -s 150 -w /tmp/ar-source.wav "السلام عليكم، هذا اختبار قصير."
for lang in en fr ar; do
  ffmpeg -v error -y -i "/tmp/${lang}-source.wav" -ar 16000 -ac 1 -c:a pcm_s16le "fixtures/audio/${lang}.wav"
done
```

## SHA-256

| File | SHA-256 |
| --- | --- |
| `en.wav` | `e84ef5de3fed91f5f7b045b8da13d01bfb896a76641ad7d51511c9c7411b7ca8` |
| `fr.wav` | `e5dabd486e18b07fd8985542b9c1b851ccc058353aeb67561ab67e1cfb9f5924` |
| `ar.wav` | `fda7588bd7ca73d3aa9541416a40ea23ef625bd4c5195379b2f9ab1ad9400953` |
