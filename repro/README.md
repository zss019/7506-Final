# Reproducing the course report

Run commands from the repository root. This evaluation workflow is based on upstream commit `bff8cd954907f1c35819e23db5cd26f37eb60b39`. It uses the released test data in their original order. The historical experiment used Python 3.10, PyTorch 2.1.0 and CUDA 12.1 on an RTX 3090. The checkpoint verification below used Python 3.12.4, PyTorch 2.4.0+cu121, CUDA 12.1 and an RTX 4070 Ti SUPER. It does not retrain any model or call an LLM API.

## What an agent can verify

| Report evidence | Available verification |
|---|---|
| Zhihu sentiment rules, Table III | Recompute all six reported accuracy/F1 values directly from the committed test labels. |
| Full CIMDL, Tables II, IV and VI | Both supplied checkpoints strictly load with all encoder and classifier parameters. The replay values below are measured from the checkpoints. The historical aggregate rows differ. Fresh inference requires access to the two files under **Checkpoint access**. |
| Local checkpoint replay records | [Frozen verification outputs](verified/) include per-example predictions and metrics for both complete splits and the legacy Zhihu subset. These record this audit only. The metrics can be independently recomputed without PyTorch. |
| Direct-prompt LLMs, Tables II and VI | Run `python verify_report.py` to re-score the six archived prediction columns against their historical gold labels. The five positional Zhihu differences are documented in the root README. |
| Plain RoBERTa and full-minus-transfer gains | Historical comparisons. The baseline and ablation checkpoints and original predictions are unavailable in this release. |
| Pooling, other removals, auxiliary-loss sweep | Historical results. Separate variant checkpoints/configurations or original predictions and metric logs are pending. |
| Four qualitative cases | [Appendix B](../appendix.pdf) contains human labels and the documented model decisions. It does not give case-level LLM outputs. |

### 1. Check the no-install path

Python 3.12 and the repository files suffice. The three top entries in the comparison below use all 894 valid Zhihu test rows.

```bash
python evaluate.py --dataset zhihu --rule comment --out outputs/check-rule-comment
python evaluate.py --dataset zhihu --rule reply --out outputs/check-rule-reply
python evaluate.py --dataset zhihu --rule agreement --out outputs/check-rule-agreement
python evaluate.py --dataset zhihu --predictions repro/verified/zhihu-all/predictions.csv --out outputs/check-saved-zhihu
python evaluate.py --dataset sciencenet --predictions repro/verified/sciencenet-all/predictions.csv --out outputs/check-saved-sciencenet
```

| Rule | Accuracy | Macro-F1 |
|---|---:|---:|
| Comment polarity | 72.04 | 62.43 |
| Reply polarity | 72.26 | 56.51 |
| Agreement of polarities | 32.66 | 32.40 |

### 2. Checkpoint access

Download both checkpoints from the [public Hugging Face snapshot](https://huggingface.co/YiMohongbai/DASE7506-FINAL/tree/901305ea239d37a62974a9249a0c0ca2ecd3c7f7) into `checkpoints/` from the repository root:

```bash
hf download YiMohongbai/DASE7506-FINAL Text_MLT_Causual_RNN_ATT.ckpt Text_MLT_Causual_RNN_ATT-kxw.ckpt --revision 901305ea239d37a62974a9249a0c0ca2ecd3c7f7 --local-dir checkpoints
```

The [root README](../README.md#run-inference-from-the-checkpoints) also provides individual browser download links. To use an existing copy, pass `--weights-dir PATH` pointing to the folder with the two files listed below.

| Dataset | File | SHA-256 |
|---|---|---|
| Zhihu | `Text_MLT_Causual_RNN_ATT.ckpt` | `fd712d486fe997d23a13dbc4611e61d6cf435c739e9c1b1e641d9f61169afead` |
| ScienceNet | `Text_MLT_Causual_RNN_ATT-kxw.ckpt` | `9324afca163db496de128d1a6baf30fbb0cf2cd414f9c57d7fce582909e27178` |

The evaluator validates the checkpoint digest before deserialization and loads it strictly. [Dataset settings](datasets.json) fix input lengths (100 / 64), hidden sizes (128 / 64), relation labels, test fingerprints and reference scores. The same tokenizer encodes both input sequences, following the original model. Encoder parameters come entirely from the task checkpoint. Small upstream assets are included locally to allow offline checkpoint loading:

- Chinese RoBERTa vocabulary and encoder configuration from [hfl/chinese-roberta-wwm-ext, pinned revision](https://huggingface.co/hfl/chinese-roberta-wwm-ext/tree/5c58d0b8ec1d9014354d691c538661bf00bfdb44).
- Sentence-matching encoder configuration from [DMetaSoul/sbert-chinese-qmc-domain-v1, pinned revision](https://huggingface.co/DMetaSoul/sbert-chinese-qmc-domain-v1/tree/25a28159ba2986912df1f5553c0d7b50202f9530).

### 3. Run inference from the weights

Use Python 3.12. Create and activate a clean environment:

```bash
python -m venv .venv
# Linux/macOS shell
. .venv/bin/activate
# Windows PowerShell equivalent
# .\.venv\Scripts\Activate.ps1
```

Choose one PyTorch installation for your hardware. CPU example (Windows/Linux):

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-eval.txt
```

NVIDIA CUDA 12.1 example (Windows/Linux):

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-eval.txt
```

The [Windows CPU environment lock](windows-cpu.lock.txt) lists the resolved versions
from an isolated Python 3.12.5 environment. After installing the CPU PyTorch wheel,
use `python -m pip install -r repro/windows-cpu.lock.txt` to select those exact versions.
The local runtime checks cover Windows. The Linux commands follow the same evaluation
path and have not been independently run here.

Run the following with both checkpoints in place. Each command writes a **new** output directory. To repeat, select a different output directory. `--device auto` uses CUDA when available and otherwise CPU. Use `--device cuda` to require the GPU used for comparison. The documented CUDA replay used batch size 128, seed 1, float32, deterministic algorithms and disabled TF32.

```bash
python evaluate.py --dataset zhihu --scope all --device auto --seed 1 --batch-size 128 --out outputs/check-zhihu-all
python evaluate.py --dataset sciencenet --scope all --device auto --seed 1 --batch-size 128 --out outputs/check-sciencenet-all
python evaluate.py --dataset zhihu --scope legacy128 --device auto --seed 1 --batch-size 128 --out outputs/check-zhihu-legacy
```

`metrics.json` contains the row count, gold-by-prediction confusion matrix, accuracy, macro-F1, per-class F1 in the named label order, device, software version, seed and checkpoint digest. Values are on a 0–100 scale. For checkpoint runs, `matches_report_at_2_decimals` compares accuracy, macro-F1 and **every** class F1 with the published row. A normal process exit means the evaluator completed; inspect this field to determine whether the numbers matched. `predictions.csv` contains one prediction per selected line. The original training entry point remains `run.py` and is not needed for these commands.

### 4. Interpret the comparison

| Checkpoint and test scope | N | Replay accuracy | Report accuracy | Replay macro-F1 | Report macro-F1 | Replay / report conflict F1 |
|---|---:|---:|---:|---:|---:|---:|
| Zhihu, all | 894 | 87.58 | 87.63 | 81.90 | 82.02 | 92.04 / 92.06 |
| Zhihu, upstream batch-128 iterator | 768 | 88.02 | 87.63 | 82.48 | 82.02 | 92.33 / 92.06 |
| ScienceNet, all | 2,000 | 76.10 | 76.20 | 60.92 | 61.00 | 24.27 / 24.27 |

The table uses CUDA. A second installation in a clean Windows CPU environment
completed all 894 Zhihu pairs using the same weights, seed and batch size.
It obtained accuracy 87.25 and macro-F1 81.51. Its [metrics and row-level predictions](verified/zhihu-all-cpu/)
are separate from the CUDA records. The CUDA and CPU random samplers can yield
different predictions. A clean clone of the prepared code also reproduced all
2,000 ScienceNet verification predictions on the audited CUDA machine.

Fresh processes on the same audited CUDA machine produced identical per-line predictions for each full split when the seed and batch size were fixed. The legacy batch iterator uses the number of batches as the divisor in its remainder check. At batch size 128 it omits the last 126 Zhihu pairs, and includes every ScienceNet pair. The `legacy128` switch selects the upstream row set independently of the inference batch size. The original training script sets a seed before training, and its subsequent test uses hard Gumbel sampling. An evaluation-only replay with seed 1 reset immediately before inference cannot reconstruct the random state following training. Device, batch layout and runtime can also affect this path.

A single unweighted accuracy over all 894 Zhihu pairs cannot round to the published 87.63%. With 768 rows, 673 correct predictions would yield that number. This is evidence about possible denominators; the original row IDs and evaluation record are needed to confirm the historical scope. The rule rows match the full 894-row scope. Do not change the seed to select a run that happens to match the paper.

### 5. Score an additional export aligned to the public split

The same no-install scorer accepts an original prediction export. Use UTF-8 CSV with headers `line_id,prediction`. The ID is the physical **one-based** line number in the released test file, and the prediction is the numeric relation label. Zhihu uses 0 support and 1 conflict. ScienceNet uses 0 conflict, 1 neutral and 2 support. Gold labels are always read from the hashed test file. Additional CSV columns are ignored. Missing, duplicate or unexpected IDs cause an error.

For example, after an archival export is supplied as `archives/sciencenet-no-ct.csv`, run:

```bash
python evaluate.py --dataset sciencenet --scope all --predictions archives/sciencenet-no-ct.csv --out outputs/check-original-no-ct
```

The LLM workbook exports use their own gold labels and are handled by `verify_report.py`. Further ablation verification would require the original predictions or variant checkpoints and settings. For the Zhihu and ScienceNet full-model rows, request the original evaluation command, split/subset, batch size, RNG state or archived predictions and the checkpoint-to-run mapping. The setup tables and published aggregate scores alone cannot supply missing predictions.
