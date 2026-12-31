# GroovaMusic Producer listening samples

Generated with [vLLM-Omni 925e331fe](https://github.com/sphinxkkkbc/vllm-omni/commit/925e331fe66a8c7b03b16f752b5b56c595e80d66) on one RTX 3090. Four simultaneous requests used different original lyrics and styles, with ABC disabled. Each WAV contains 32 seconds of unedited stereo 48 kHz audio. Open a track to listen or download it.

## [Paper Boats](https://cdn.jsdelivr.net/gh/sphinxkkkbc/vllm-omni@704a600edf4770afd3ac12a85a8e2af5c4aea432/01-paper-boats.wav)

Mandarin acoustic folk, warm male voice, fingerpicked guitar, soft cello, 90 BPM, vocals from the first bar

[Request JSON](01-paper-boats.json) · seed 420

```text
[verse]
我把纸船放进小河
它带着红色的邮戳
桥下的风轻轻问我
你要把信寄给哪个
[chorus]
顺着水呀慢慢走
过了石桥向左拐
有个扎着辫子的女孩
还在等那封信来
```

## [Night Bus](https://cdn.jsdelivr.net/gh/sphinxkkkbc/vllm-omni@704a600edf4770afd3ac12a85a8e2af5c4aea432/02-night-bus.wav)

English disco funk, bright female lead vocal, syncopated electric bass, dry claps, crisp rhythm guitar, 116 BPM

[Request JSON](02-night-bus.json) · seed 421

```text
[verse]
Last bus rolling down the avenue
I got a paper ticket torn in two
The driver taps a beat against the wheel
I kick the floor with my silver heels
[chorus]
Take the long way home tonight
Turn the corners into light
Let the city sing along
Every stop another song
```

## [Orange Soda](https://cdn.jsdelivr.net/gh/sphinxkkkbc/vllm-omni@704a600edf4770afd3ac12a85a8e2af5c4aea432/03-orange-soda.wav)

Mandarin female vocal, sparkling city pop, electric piano, catchy vocal hook, bright summer groove, 104 BPM

[Request JSON](03-orange-soda.json) · seed 422

```text
[verse]
橘子汽水冒着泡
你把冰块偷偷倒
午后的蝉没完没了
我一抬头你在笑
[chorus]
夏天是一颗糖
融化在你的手掌
我把单车停在老地方
等你一起追夕阳
```

## [Radio Tower](https://cdn.jsdelivr.net/gh/sphinxkkkbc/vllm-omni@704a600edf4770afd3ac12a85a8e2af5c4aea432/04-radio-tower.wav)

English alternative rock, gritty male lead, distorted guitars, punchy live drums, big anthemic chorus, 130 BPM

[Request JSON](04-radio-tower.json) · seed 423

```text
[verse]
I climbed the hill with a broken wire
Above the town and the factory fire
A little red light was blinking slow
I tuned the dial to the world below
[chorus]
Can you hear me from the tower
Can you hear me through the rain
Turn it up and give it power
Let the signal rise again
```

## Reproduction

Start the server using the [recipe](https://github.com/sphinxkkkbc/vllm-omni/blob/925e331fe66a8c7b03b16f752b5b56c595e80d66/recipes/inclusionAI/GroovaMusic-RTX3090.md). Copy the Python clients to a scratch directory before running them. The client writes WAV and JSON files in the working directory. Install requests and numpy, then set `M` to the model name served on port 45793.

```bash
export M=/path/to/GroovaMusic
python bench.py 4 12 warm
python songs.py
```
