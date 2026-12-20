# Confidence-Gated Q&A Reasoning for Zero-Shot Meme Hate Detection

Hateful memes are hard to classify because the meaning often comes from how the image and the text work together. This project tests a confidence-gated pipeline for zero-shot hateful meme detection. A Vision-Language Model (VLM) first makes a direct prediction and a confidence score. Only when the confidence falls below a threshold does the model run a second, structured reasoning step (Chain-of-Thought, Atomic Fact Extraction, or question answering) to reassess the meme.

Everything is strictly zero-shot. No model is fine-tuned.

## Architecture

```text
                 meme image + meme text
                          |
                          v
          +-------------------------------+
          |  Stage 1: direct prediction   |
          |  VLM answers "yes" / "no"     |
          |  confidence = P(label) from   |
          |  the yes/no token likelihoods |
          +-------------------------------+
                          |
              confidence >= threshold ?
                 /                 \
               yes                  no
               /                     \
              v                       v
     keep the direct       +------------------------------+
       prediction          |  Stage 2: refinement         |
                           |  one reasoning strategy:     |
                           |  - Atomic Fact Extraction    |
                           |  - Chain-of-Thought          |
                           |  - Static QA                 |
                           |  - Dynamic QA                |
                           |  -> final verdict parsed     |
                           +------------------------------+
               \                     /
                v                   v
          +-------------------------------+
          |  Stage 3: evaluation          |
          |  accuracy, macro F1, hateful  |
          |  F1 / recall, net correction  |
          |  gain, tables and plots       |
          +-------------------------------+
```

**Models.** Stage 1 compares three open VLMs from Hugging Face:

- `Qwen/Qwen3-VL-8B-Instruct`
- InternVL3-8B
- LLaVA-OneVision-Qwen2-7B

Each model gets the meme image and its overlaid text with a yes/no question. The probabilities of the "yes" and "no" answer tokens give the prediction and its confidence score. The model also writes a short reason.

**Confidence gate.** Qwen3-VL had the best accuracy in Stage 1, so it is the base model for Stage 2. Each example whose confidence is below the threshold (0.60, 0.75, 0.85 or 0.95) goes to refinement. Refinements are computed once at the highest threshold and reused for the lower thresholds, which saves GPU time.

**Refinement strategies.**

| Strategy | What the model is asked to do |
|---|---|
| `atomic` | List the visual and textual facts first, explain how they interact, then decide |
| `cot` | Reason step by step, then decide |
| `static_qa` | Answer a fixed set of questions about target and hostility, then decide |
| `dynamic_qa` | Write its own questions about the meme, answer them, then decide |

**Metrics.** Accuracy, macro F1, hateful-class F1 and recall, refinement rate, and net correction gain (corrections made minus new errors introduced by refinement).

## Project structure

```text
.
├── Codes/
│   ├── initial_prediction_qwen.py       # Stage 1, Qwen3-VL
│   ├── initial_prediction_internvl.py   # Stage 1, InternVL3
│   ├── initial_prediction_llava.py      # Stage 1, LLaVA-OneVision
│   ├── vlm_comparison.py                # Ranks the Stage 1 models
│   ├── confidence_guided_refinement.py  # Stage 2, threshold x strategy ablation
│   ├── final_output_evaluation.py       # Stage 3, tables and plots
│   └── Output/                          # Metrics, summary, tables and plots
├── Jobs/                                # SLURM job scripts (one per step)
├── requirements.txt
└── README.md
```

## Results

Evaluated on a fixed 3,000-example English subset of the Hateful Memes benchmark (1,064 hateful, 1,936 non-hateful).

### Stage 1: choosing the VLM

| Model | Accuracy | Macro F1 | Hateful F1 | Hateful recall |
|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | **0.7177** | 0.7027 | 0.6360 | 0.6955 |
| InternVL3-8B | 0.7057 | **0.7031** | **0.6755** | **0.8637** |
| LLaVA-OneVision-Qwen2-7B | 0.6497 | 0.6366 | 0.5677 | 0.6485 |

Qwen3-VL has the best accuracy, while InternVL3 is better on every hateful-class metric, with recall 17 points higher. Qwen3-VL was chosen because the class balance (65% non-hateful) is close to real moderation traffic, where overall reliability matters. InternVL3 would likely be the better base model if hateful-class recall were the main goal.

### Stage 2: choosing the refinement strategy

Best threshold per strategy. *Refined* is the number of the 3,000 examples sent to refinement.

| Strategy | Threshold | Accuracy | Macro F1 | Refined | Net gain |
|---|---|---|---|---|---|
| Atomic Fact Extraction | 0.95 | **0.7230** | **0.7109** | 653 | **+16** |
| Chain-of-Thought | 0.60 | 0.7187 | 0.7049 | 371 | +3 |
| Dynamic QA | 0.85 | 0.7173 | 0.7063 | 495 | -1 |
| Static QA | 0.75 | 0.7150 | 0.7070 | 426 | -8 |
| Direct prompting (no refinement) | - | 0.7177 | 0.7027 | 0 | - |

Atomic Fact Extraction is the only strategy that beats the baseline on both metrics, and it leads at every threshold. Three of the four strategies do not help, and two make results worse. Static QA reaches the highest hateful recall in the study (0.7961 at t=0.95) but also the worst net gain (-17). Asking the model again and again whether something is hostile seems to push it toward "yes". Atomic Fact Extraction separates observation from judgment, which looks like the reason it works.

### Stage 3: where the threshold should sit

More refinement is not better. At the best setting (t=0.95) only 21.77% of examples are refined and the other 78% keep their direct prediction. For the weaker strategies, raising the threshold changes more predictions without improving accuracy. The gate both saves computation and stops reasoning from overturning predictions that were already correct.

The full ablation is in `Codes/Output/Step3_final_results/tables/Step3_refinement_ablation_table.csv`.

## Data

The dataset is not included in this repository. The scripts stream it directly from the Hugging Face Hub:

- Dataset: [`emily49/hateful_memes_train_dev`](https://huggingface.co/datasets/emily49/hateful_memes_train_dev), a copy of the Facebook AI Hateful Memes benchmark.
- The first 3,000 examples of the `train` split are used (`MAX_RECORDS = 3000`).

If the dataset requires you to accept its terms, log in first:

```bash
huggingface-cli login
```

Model weights are downloaded automatically on the first run and cached in `hf_cache/` (ignored by git). The per-example prediction files (`*.jsonl`) are also not included because they contain the meme text. Running Stage 1 and Stage 2 recreates them.

## Setup

Requirements: Python 3.9+ and a GPU with about 24 GB of memory (the experiments ran on NVIDIA L4 GPUs).

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the pipeline

```bash
# Stage 1: direct zero-shot predictions
python Codes/initial_prediction_qwen.py
python Codes/initial_prediction_internvl.py
python Codes/initial_prediction_llava.py
python Codes/vlm_comparison.py

# Stage 2: confidence-gated refinement ablation (needs the Qwen3 Stage 1 predictions)
python Codes/confidence_guided_refinement.py

# Stage 3: tables and plots
python Codes/final_output_evaluation.py
```

### On a SLURM cluster

The `Jobs/` folder has one job script per step. They were written for the Leiden ALICE cluster, so change the `module load` lines, the partition and the conda environment name for your cluster. Submit from the repository root:

```bash
mkdir -p Logs
sbatch Jobs/job_initial_prediction_qwen.sh
```

## Outputs

`Codes/Output/` contains:

- `Step1_*_metrics.json`: per-model metrics, and the model ranking with a bar chart
- `Step2_qwen3_ablation_metrics/`: metrics for every strategy and threshold
- `Step2_qwen3_ablation_summary.json`: all ablation runs, ranked
- `Step3_final_results/tables/`: CSV and LaTeX tables
- `Step3_final_results/plots/`: initial vs. best comparison and threshold vs. accuracy plots

## Team

Group project for the NLP course at Leiden University by Divyanshi Singh, Nallathambi Vethiappan, Deepak Somesh K J and Benard Wanyande.
