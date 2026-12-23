## WildSongBench E2E smoke

YuE2-3B ran on vLLM-Omni main `cc2769c19237d99c8d9a7e595206036107b6bd75` using the stock YuE2 deployment YAML. The benchmark ran at `63caea6aada455fe4e2fa5fe731c1b39491c65a2` with vLLM 0.35.0 on one NVIDIA GeForce RTX 4080 (32 GiB). The source archives emitted an Omni version warning (0.34.0.dev0). The revisions above identify the actual source trees.

The client used the first four rows of m-a-p/WildSongBench prompts.jsonl (Git blob ebcf82ca3f6dd33864d34812c749b68698ceb270). All four references routed to Chinese scoring. No English PER was measured.

```bash
python -m benchmarks.music.bench_music --model "$MODEL" \
  --dataset-path "$D/prompts.jsonl" --output-dir "$OUT" \
  --num-prompts 4 --max-concurrency 4 --candidates-per-prompt 2 \
  --per-eval --asr-repeats 4
```

No warmups, request seed, CoT override or generation budget override. Generation timeout was 600 s. Qwen/Qwen3-ASR-1.7B ran separately on the same GPU with CUDA Graph capture (PIECEWISE and FULL), max model length 8192, max sequences 1, 1 GiB KV cache and GPU memory utilization 0.23. The client sent temperature 0, omitted language and output token limits, and used the default 300 s HTTP operation timeout.

- 8/8 WAVs generated, 0 truncated, 48 kHz stereo. Generation took 294.67 s for 1,407.99 s of audio (4.78 audio s/s). Mean duration was 176.00 s. RTF P50/P95 was 0.79/0.83 and E2E latency P50/P95 was 141.67/152.31 s.
- 32/32 sequential ASR calls returned HTTP 200. Scoring took 109.53 s outside generation timing. All four transcripts for each WAV were identical. Lowest PER per pass and candidate yielded Chinese micro PER **14.32%** (182 edits / 1,271 reference units).
- Configured concurrency was 4. vLLM's per-second peak counter reported 5 because it counts requests touching the same one-second bucket. This smoke covers four prompts only.

| Prompt (zero-based) | Selected WAV | Edits / units | PER |
|---|---|---|---|
| 0 | 0001.wav | 21 / 318 | 6.60% |
| 1 | 0002.wav | 113 / 509 | 22.20% |
| 2 | 0005.wav | 22 / 96 | 22.92% |
| 3 | 0007.wav | 26 / 348 | 7.47% |
