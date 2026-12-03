# HUM code: Hear, Understand, Match

Code for **HUM**, our entry to the [XACLE Challenge 2027](https://xacle.org/2027/) (team `Ali_VT`, Virginia Tech,
CS 5814 Deep Learning, Fall 2026). The task is to predict how well a generated audio clip matches its text prompt,
as rated by human listeners on a 0–10 scale.

**Main idea.** An *AI listener*: Qwen2.5-Omni-7B, fine-tuned with LoRA to answer
*"Does this audio contain the sound events described by "[prompt]"? Answer Yes or No."*
The predicted score is 10 × sigmoid(logit(Yes) − logit(No)).

## Results (development test set, SRCC)

| System (submission index) | Seen generators | Mean over 8 unseen generators* |
|---|---:|---:|
| 1 · AI listener | 0.705 | **0.685** |
| 2 · Full HUM (AI listener + CLAP expert + gate, one network) | **0.714** | – |
| 3 · CLAP fusion | 0.614 | 0.574 |
| 4 · Fallback grader (official baseline recipe) | 0.563 | 0.469 |

*Leave one generator out: the generator is removed from training and checkpoint selection, then the model is tested
on that generator's clips. Full HUM was run on 3 of the 8 generators (it ties the AI listener there: 0.617 vs 0.626).

## How the code is organized

All notebooks run on **Google Colab** and keep their files in a Google Drive folder, `MyDrive/HUM`
(embeddings, predictions, trained weights, results). Run them in this order:

| Notebook | What it does | Runtime |
|---|---|---|
| `01_download_and_embeddings` | Downloads the development set and the official baseline code, extracts M2D-CLAP audio and text embeddings, saves the index files | GPU |
| `11_human_clap_cache` | Extracts Human-CLAP audio and text embeddings | GPU |
| `06_hidden_generator_test` | Grader on M2D-CLAP embeddings (official baseline recipe, plus loss variants) with each generator hidden, 3 seeds, with bootstrap comparisons | GPU |
| `12_gating_fusion` | CLAP fusion: two baseline-style heads (M2D-CLAP, Human-CLAP) and a per-clip gate, trained with the official loss, 3 seeds | CPU or L4 |
| `09_qwen7b_all_runs` | First version of the AI listener runs (all generators and hidden generators); `16` retrains with the same settings | A100 |
| `16_finish_hum` | **Main pipeline.** Evaluation-set features; AI listener (System 1); full HUM network (System 2); remaining hidden-generator runs and seeds; bootstrap significance tests; submission CSVs. About 15 h on one A100, resumable | A100 |
| `17_fix_system3_clap_fusion` | Rebuilds System 3 predictions from the model trained in `12` | CPU |
| `19_clap_fusion_hidden_generators` | CLAP fusion with each of the 8 generators hidden, 3 seeds | GPU |
| `18_package_submission` | Fills the organizers' YAML template, writes `Ali_VT.zip`, runs the official submission checker | CPU, ~5 min |
| `20_hum_demo` | Live demo: AudioLDM 2 generates a sound from a typed prompt and the AI listener scores it; real challenge clips | L4 |

`hum_metrics.py` holds the metric functions (SRCC, LCC, KTAU, MSE, same as the official `evaluate.py`).
Each notebook installs its own pinned packages in its first cell (`transformers==4.57.1`, `peft==0.17.1`;
the demo also uses `diffusers==0.35.2`).

## Data and models

- **Development set:** downloaded automatically by the notebooks from the organizers' public link.
- **Evaluation set:** request it from the organizers (see the XACLE 2027 page) and paste the link into `EVAL_LINK` in `16_finish_hum`.
- **Pre-trained models (all on the challenge's approved list):** [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)
  (Thinker only; never used to generate audio), [M2D-CLAP v0.5.0](https://github.com/nttcslab/m2d/releases/tag/v0.5.0),
  [Human-CLAP](https://github.com/sarulab-speech/Human-CLAP) (`human-clap-wsce-mae`, with the `laion/clap-htsat-fused` processor).
- **Trained weights** are not included in this repository (each LoRA adapter is about 160 MB).
- AudioLDM 2 is used only in the demo notebook, not in any submitted system.

## Training settings (AI listener)

LoRA rank 16 (alpha 32, dropout 0.05) on the q, k, v, o, gate, up and down projections of all 28 decoder layers
(about 40M trainable parameters); binary cross-entropy against the human score ÷ 10; 2 epochs over the 7,500
training clips; effective batch 18; learning rate 1e-4 with cosine decay; best checkpoint by validation SRCC,
checked every half epoch. Full HUM: CLAP expert pre-trained alone, then one epoch end to end (learning rates
2e-5 LoRA, 1e-4 expert, 1e-3 gate; gate starts at 0.88 trust in the AI listener).

## Team

Afeef Ali, Kean Jaldin Guzman, Erdem Yilmaz, Anthony Merino (Virginia Tech).

*AI use: much of this code was drafted with an AI assistant (Claude, by Anthropic) and reviewed, run and
tested by the team.*
