# text2asset

Forma-Pipe 0.4.5 + Hullyeah 0.3.0 procedural 3D post-training stack for `allenai/Molmo3-4B`.

## Layout

- `posttrain/env/`: Forma wasm runtime (`forma.py`), Hullyeah audit (`hullyeah.py`), numpy rasterizer (`raster.py`, `maps.py`), sandbox harness & worker pool (`harness.py`, `pool.py`), target builder (`targets.py`), and geometric/visual reward (`reward.py`).
- `posttrain/agent/`: Multi-turn part-by-part session & clean/legacy observation builder (`session.py`), deterministic literal/color/triangle auto-tuner (`auto.py`, `params.py`), feedback analyzer (`feedback.py`), `# @part` parser (`program.py`), prompts (`prompts/`), and evaluation runner (`run.py`).
- `posttrain/data/`: Procedural Forma-Pipe generator (`autogen_forma.py`, 8 families / 40 subtypes), append-friendly verified pair store (`sample_store.py`), multi-turn replay builder (`replay.py`), and Parquet dataset packer (`pack_parquet.py`).
- `posttrain/models/`: `allenai/Molmo3-4B` integration, LoRA targeting, and chunked CE loss (`molmo3.py`).
- `posttrain/sft/`: Multi-turn SFT trainer (`sft_replay.py`), 2×GPU 1F1B pipeline (`pipe_2gpu.py`), background augmentation (`bg_aug.py`), and prompts (`prompts/`).
- `posttrain/algo/`: Losses (`losses.py`), prompt formatting (`prompting.py`), and reward batcher (`rewarder.py`).
- `posttrain/train_rl.py`: On-policy RL / OPD trainer.
- `posttrain/tests/`: Local and GPU unit test suite.
- `tools/`: Kaggle 2×T4 job runners (`run_sft_kaggle.py`, `run_agent_kaggle.py`).

## Dataset Store (`dataset/sample/`)

Each sample lives in its own self-contained folder `<id>/{program.forma, meta.json, ref_045.webp, ref_135.webp, ref_225.webp, ref_315.webp}`:

```powershell
# Append more verified procedural pairs (auto-advances seeds, skips existing)
.venv\Scripts\python.exe posttrain\data\autogen_forma.py --out dataset\sample --count-per-family 30 --workers 8
# Verify & append external teacher JSONL or .forma directory
.venv\Scripts\python.exe posttrain\data\sample_store.py ingest --src teacher.jsonl --out dataset\sample --source teacher
# Summarize & build visual gallery, or replay all stored pairs into multi-turn SFT data
.venv\Scripts\python.exe posttrain\data\sample_store.py stats --dir dataset\sample --gallery results\dataset_sample_gallery.png
```

## Quick Test

```powershell
.venv\Scripts\python.exe -m pytest -q posttrain\tests
```
