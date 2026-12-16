# emotion latent space experiment

probing wav2vec2's internal layers to see if emotion is an emergent geometric property of its latent space

**finding:** there's a direction in wav2vec2's layer 5 that separates angry from happy speech, and it carries over to new speakers. build it from 23 actors, test it on the 24th, and it picks the angrier of two matched clips **96.9%** of the time (chance is 50%). it works for all 24 actors.

you compute it as `angry_embedding - happy_embedding`, average across speakers, and add that one 768-dim vector to the features of new speech. this is activation steering math (a difference of means, added to a model's internal features), done on audio. the steered features go through a separate decoder to become sound, so wav2vec2 itself doesn't keep running on them.

![emotion clusters in wav2vec2 layer 5](outputs/l5_emotion_umap_centroids.png)

*UMAP of layer 5 embeddings. the emotions overlap a lot here: the emotion direction is a small, consistent shift, and it's much easier to see when you compare each speaker with themselves.*

## what is this

so i had this idea - wav2vec2 is trained on raw audio with no labels at all, just self-supervised learning. but when you look at the embeddings it produces... clips with the same emotion are slightly closer together, even across different speakers.

which got me thinking: is there a direction in this space that corresponds to emotion? maybe you could just do `embedding + anger_direction` and make speech sound angrier?

turns out: there is one, and it's shared across all 24 speakers!! wohoo

## how it works

i took the RAVDESS dataset (24 actors saying the same sentences with different emotions) and extracted wav2vec2 embeddings from layer 5. for each actor, i computed `angry_embedding - happy_embedding`. then averaged all those difference vectors together.

that gives you one 768-dim vector - the "emotion axis".

now for any new audio:
1. extract its wav2vec2 embedding
2. add some multiple of the emotion axis to it
3. run through a mapper network i trained (converts embeddings back to mel spectrograms)
4. vocode with hifi-gan

to my ear it shifts the emotion, with some audio quality loss. i haven't run a listening test, so the numbers below are about the direction and don't score the steered audio.

![mel comparison](mel_comparison.png)

*mel spectrograms before vs after steering along the emotion axis.*

## whats in here

the important files:
- `tts.py` - text to speech with emotion blending
- `scripts/core/emotion_steer_final.py` - the actual steering code
- `scripts/core/train_mapper_final.py` - training the embedding→mel mapper
- `scripts/wav2vec2_experiments/build_global_axis.py` - builds the emotion axis
- `scripts/wav2vec2_experiments/validate_24_actors.py` - tests it on actors it wasn't built from (only needs numpy)

pretrained stuff in `models/`:
- `emotion_axis_layer5.npy` - the emotion direction (768 floats), built from the first 4 actors
- `hifigan/` - vocoder weights

data:
- RAVDESS audio - download it separately
- `embeddings/` - precomputed wav2vec features
- `checkpoints/` - mapper model weights

## usage

steer existing audio:
```bash
python scripts/core/emotion_steer_final.py --input voice.wav --slider 0.5 --output out.wav
```
slider goes from -1 (less intense) to +1 (angrier)

tts with emotion control:
```bash
python tts.py --text "whatever" --ref_calm calm.wav --ref_angry angry.wav --alpha 0.3 --out out.wav
```

## hear it

the whole point is sound, so here's some outputs. (github doesn't autoplay `.wav`, so these just download when you click. if you want little play buttons inline you can attach them to a Release.)

- [`test_neutral.wav`](test_neutral.wav) - baseline, unsteered
- [`test_neural_calm.wav`](test_neural_calm.wav) - steered toward calm
- [`test_hifigan_calm_v2.wav`](test_hifigan_calm_v2.wav) - calm steered, hifi-gan vocoded
- [`pipeline_test_UPGRADED.wav`](pipeline_test_UPGRADED.wav) - full pipeline, upgraded mapper
- [`gt_vocode.wav`](gt_vocode.wav) - ground truth vocoder roundtrip (the quality ceiling for this setup)

## interesting findings

i re-ran the direction on all 24 actors (384 clips, 192 angry and 192 happy). each actor is tested with a direction built only from the other 23.

| test on a new actor | layer 5 | 8 pitch/loudness style features | chance |
|---|---|---|---|
| pick the angrier of two matched clips (same actor, sentence, intensity, take) | **96.9%** | 95.8% | 50% |
| label one clip, one cutoff for everyone | **76.3%** | 69.8% | 50% |

- **all 24 actors come out the right way.** with the labels shuffled 200 times, the best matched-clip score was 63.5%.
- **speakers share the direction.** agreement across actors is R = 0.56, where random directions would give about 0.20. (the first version used 4 actors: 0.63 against 0.50.)
- **it's partly prosody, with more on top.** simple prosody features do almost as well on matched clips. after removing everything they linearly explain, layer 5 still gets 90.6%.
- **it looks like arousal.** the direction was built only from angry and happy, but calm clips land at the low end, sad above them, and angry at the top (figure below). so "more intense" may describe it better than "angrier".
- **layer 5 was my pick, and it isn't proven best.** i only compared layers 3 to 9 on one actor.

![similarity heatmap](outputs/similarity_heatmap_normalized.png)

*happy (H) and angry (A) for the first 4 actors, using layer 5 plus prosody. there's no clean same-emotion pattern at this size, which is why the 24-actor test above matters.*

![arousal geometry](outputs/arousal_geometry_validation.png)

*real clips from five emotions placed along the axis. further right goes with more variation in loudness (left). the link with pitch range is weaker (right).*

## what didnt work (and why)

i tried to do real-time emotion morphing but hit a wall. after a lot of debugging i realized the problem is fundamental:

**a lot of the emotion in speech is in prosody: pitch contour, timing, rhythm.**

when someone says "i'm fine" angry vs sad:
- the words/phonemes are identical (same spectral content)
- the pitch, timing, intensity are different (prosody)

mel spectrograms dont directly encode pitch contour or timing - theyre basically a snapshot of "what frequencies are present." so modifying mels is like trying to change the emotion of a sentence by adjusting an EQ. you can make it brighter or darker, but you cant change *how* it was said.

layer 5 clearly does carry some of *how* something is said (see the numbers above). but i add one constant vector to every frame, and that can't reshape pitch or timing over a sentence.

**what would actually work:**
- explicit prosody modeling - predict and modify F0 (pitch), duration, energy separately
- end-to-end emotional TTS - models like StyleTTS2 or VITS trained for this
- voice conversion models - like OpenVoice that disentangle content from style

so yeah, the axis math is cool, but turning it into a practical emotion morpher needs a different approach entirely. 😄

## dependencies

torch, transformers, librosa, soundfile, TTS (coqui), numpy
