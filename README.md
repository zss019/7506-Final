# Reasoning About Agreement and Conflict in Online Discussions

**Direct LLM Prompting and Sentiment-Aware Multi-Task Learning**

DASE7506 Advanced Machine Learning Methods · Shang ZiShuai and Hu Changyang

This repository compares three directly prompted language models with CIMDL on Chinese comment–reply pairs. On the same 2,000 ScienceNet labels, the CIMDL checkpoint reaches **60.92 macro-F1**, ahead of DeepSeek-V3 (**52.05**). All three LLMs score higher on conflict F1. The Zhihu LLM archives and the released test split use different evaluation records.

## Reproduce the main results

From the repository root, with Python 3.12:

```bash
python verify_report.py
```

This command requires only the Python standard library and the files in the checkout. It calculates accuracy, macro-F1 and class F1 from all six archived LLM prediction columns, re-scores four saved checkpoint runs, and recomputes the three Zhihu sentiment rules. It checks the results against the recorded values, prints a Markdown table and exits with an error if a check fails. It makes no API calls.

| System and evidence | Zhihu N | Zhihu macro-F1 | ScienceNet N | ScienceNet macro-F1 | ScienceNet conflict F1 |
|---|---:|---:|---:|---:|---:|
| Qwen-Max, archived | 768 | 60.10 | 2,000 | 51.14 | 40.20 |
| DeepSeek-V3, archived | 768 | 63.50 | 2,000 | 52.05 | 36.93 |
| Llama 3.3, archived | 768 | 60.53 | 2,000 | 48.44 | 40.41 |
| CIMDL, full-split CUDA replay | 894 | 81.90 | 2,000 | 60.92 | 24.27 |
| CIMDL, previously reported | unconfirmed | 82.02 | 2,000 | 61.00 | 24.27 |

On Zhihu the three LLM workbooks agree with each other on their 768 gold labels. At five one-based positions (254, 255, 350, 539, 626), those labels differ from the first 768 released test labels. The archive contains no text IDs. The script preserves the workbook gold labels for the historical LLM results. The Zhihu file mapped to Qwen-Max has a generic filename; its predictions reproduce every reported Qwen-Max metric. [Archive source filenames and hashes](repro/llm/sources.json)

## Run inference from the checkpoints

The two trained checkpoints (1.65 GB total) are public on [Hugging Face](https://huggingface.co/YiMohongbai/DASE7506-FINAL/tree/901305ea239d37a62974a9249a0c0ca2ecd3c7f7). From the repository root, use the Hugging Face CLI to download the exact revision used below. No account or access token is required.

```bash
hf download YiMohongbai/DASE7506-FINAL Text_MLT_Causual_RNN_ATT.ckpt Text_MLT_Causual_RNN_ATT-kxw.ckpt --revision 901305ea239d37a62974a9249a0c0ca2ecd3c7f7 --local-dir checkpoints
```

For a browser download, save both files in `checkpoints/` under their original names. The evaluator verifies each SHA-256 digest against [the dataset configuration](repro/datasets.json) before loading the model.

| Dataset | Direct download |
|---|---|
| Zhihu | [Text_MLT_Causual_RNN_ATT.ckpt](https://huggingface.co/YiMohongbai/DASE7506-FINAL/resolve/901305ea239d37a62974a9249a0c0ca2ecd3c7f7/Text_MLT_Causual_RNN_ATT.ckpt?download=true) |
| ScienceNet | [Text_MLT_Causual_RNN_ATT-kxw.ckpt](https://huggingface.co/YiMohongbai/DASE7506-FINAL/resolve/901305ea239d37a62974a9249a0c0ca2ecd3c7f7/Text_MLT_Causual_RNN_ATT-kxw.ckpt?download=true) |

The tokenizer and encoder configurations are included in this repository. Each checkpoint contains the parameters for both encoders.

Create and activate a Python 3.12 virtual environment. For CPU inference on Windows or Linux:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-eval.txt
python evaluate.py --dataset zhihu --device cpu --out outputs/zhihu-cpu
python evaluate.py --dataset sciencenet --device cpu --out outputs/sciencenet-cpu
```

For the recorded CUDA configuration, activate a fresh environment and run:

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-eval.txt
python evaluate.py --dataset zhihu --device cuda --scope all --batch-size 128 --seed 1 --out outputs/zhihu-gpu
python evaluate.py --dataset sciencenet --device cuda --scope all --batch-size 128 --seed 1 --out outputs/sciencenet-gpu
```

Each run writes per-line predictions and a metrics JSON to a new directory. The audit used Windows, a 4070 Ti SUPER and CUDA 12.1. The model samples sentiment labels in evaluation mode. The same GPU settings gave identical predictions on repeat runs. Scores can change across devices or when testing immediately after training. The [detailed evaluation guide](repro/README.md) lists hashes, the legacy Zhihu subset, expected results, dependencies and the original experiment environment.

## Files and evidence

| Location | Contents |
|---|---|
| `verify_report.py`, `evaluate.py` | Archive scoring, inference and per-example output |
| `repro/llm/` | Row-level LLM predictions and archived gold labels exported from six workbooks; record numbers preserve workbook order |
| `repro/verified/` | Saved predictions and metrics from the course checkpoint replays |
| `zhihu_dataset/data/`, `ScienceNet_dataset/data/` | Released train/dev/test data. The columns are comment, reply, their two sentiment labels and the relation label |
| `repro/datasets.json`, `repro/assets/` | Class orders, dimensions, token limits, fingerprints, tokenizer vocabulary and encoder configurations |
| `models/`, `pytorch_pretrained/`, `run.py`, `train_eval.py`, `utils.py` | CIMDL architecture and the original training implementation |
| [Online appendix](appendix.pdf) | Binary LLM prompt example and four ScienceNet cases |

RoBERTa baselines, component removals, pooling and hyperparameter sweeps are historical comparisons. Their run-level predictions and variant weights are outside this release. The three LLMs are evaluated from their saved outputs. Repeating historical hosted-model requests would be a separate experiment.

## Credits

The datasets, model, original training code and case appendix come from [the CIMDL implementation](https://github.com/zss019/CIMDL) accompanying *Online Opinion Conflict Interaction Recognition Based on Dependent Multi-Task Deep Learning* (ICWSM 2026). Parts of the original data loading implementation draw on [Chinese-Text-Classification-Pytorch](https://github.com/649453932/Chinese-Text-Classification-Pytorch).
