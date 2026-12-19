# LLM Korean Text Humanization

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

📢 A project by team '너 정말 핵심을 찔렀어.' ("You Really Hit the Point") in the [AIKU](https://github.com/AIKU-Official) Summer 2026 session.

🏆 **2nd Prize**, AIKU Summer 2026 Projects

## Introduction

This project develops a **generator that takes Korean text written by an AI and rewrites it to read like human writing while keeping its content**.
Building on [MASH](https://arxiv.org/abs/2601.08564), we used Korean data and KoBART, and after style-injection SFT we trained the generator with DPOP to evade detectors.

As a proxy for human-like style, we used the judgments of a separately trained detector.
We built the method on news first, then ran experiments such as transfer across six domains, further training with a stronger detector, and a blind human evaluation to check its effects and limits.

On 2,044 news test articles, the DPOP generator reached **RoBERTa ASR 79.6%, SCRN ASR 71.3%, and semantic cosine 0.988**.

## Methodology

| Step | Main idea |
|---|---|
| **1. Inverse data construction** | Rewrite human-written originals with Qwen3-8B and EXAONE-3.5-7.8B to build Human–AI pairs |
| **2. Detector training and validation** | Train and validate KLUE-RoBERTa as a binary classifier, and keep only pairs in which it separates the human original from the AI text correctly |
| **3. Style-injection SFT** | Add AI/Human style vectors and a shared fusion layer to KoBART, and train input reconstruction and conversion to human style together |
| **4. DPOP alignment** | Train further with the human original as chosen and SFT outputs caught by the detector as rejected |
| **5. Evaluation** | ASR, semantic similarity, collapse rate, prompting baseline, t-SNE, and 6×6 cross-domain evaluation |
| **6. Adversarial alignment** | Train D1 adapted to G1 outputs, then train G2 further on candidates that D1 catches |

```text
Human original ── LLM rewrite ── Human–AI pair
                                      │
                       detector validation · pair filtering
                                      │
                            Style-injection SFT
                                      │
                           hard negatives → DPOP
                                      │
                                generator G1
                                ├── evaluation · domain transfer
                                └── train D1 → further DPOP → G2
                                                                │
                                          G1/G2 comparison · human evaluation
```

- **Generator:** a model of about 0.1B parameters based on [gogamza/kobart-base-v2](https://huggingface.co/gogamza/kobart-base-v2).
- **Detector used in training:** [klue/roberta-base](https://huggingface.co/klue/roberta-base). Generator training uses the detector's scores on candidates, not its internal parameters or gradients.
- **Separate evaluation detector:** an SCRN implementation based on KoELECTRA. It is not used to build the generator's preference data.
- **Main differences from MASH:** application to Korean data and models, length-normalized DPOP, and separate adversarial alignment and human evaluation. We did not apply the paper's inference-time refinement (Stage 4).

Model architecture and losses are described in the [methodology](docs/methodology.md), and data sources and splits in the [data document](docs/data.md) (both in Korean).

## Results

### Questions and settings

| Question | Experiment |
|---|---|
| RQ1. Can the generator evade detectors while preserving content? | News test, prompting baseline, t-SNE |
| RQ2. Does evasion transfer to other domains? | SFT/DPOP evaluation over 6 source × 6 target domains |
| RQ3. Does further training with a stronger detector improve performance? | News G1→D1→G2 further training |
| RQ4. Does evasion training also raise how often people judge the text as human-written? | 4 raters judge Human/G0/G1/G2 versions of 50 articles blind |

**ASR (Attack Success Rate)** is the share of all generator outputs that a detector classifies as human-written.
The experiments in sections 1–3 use the 95th percentile of each detector's scores on human originals as the threshold.
Outputs with repetition collapse can also enter both the numerator and denominator of raw ASR, so we report the collapse rate separately.
Semantic cosine is the embedding similarity between the input AI text and the output, with embedding input truncated to 256 tokens.

### 1. News experiment

From 24,500 source news articles, we removed the articles used to train the detector, filtered pairs, and removed duplicates, which gave **20,343 pairs**.
The generator splits are train **16,266**, dev **2,033**, and test **2,044**.

| Model | RoBERTa ASR ↑ | SCRN ASR ↑ | Semantic cosine ↑ | Collapse rate ↓ |
|---|---:|---:|---:|---:|
| SFT | 72.8% | 63.3% | 0.988 | 0.3% |
| **SFT + DPOP** | **79.6%** | **71.3%** | **0.988** | 0.8% |

After DPOP, ASR rose on both detectors and semantic cosine stayed the same. The collapse rate rose by 0.5 percentage points.

<img src="results/figures/news_main_results.png" alt="News experiment" width="70%">

[Aggregate numbers and settings](results/metrics/news_main_results.json)

We extracted RoBERTa CLS representations from the Human, AI, SFT, and DPOP texts of 200 news test article IDs and visualized them with t-SNE.
SFT and DPOP outputs overlapped with the region of human originals, but this is a supporting result about the detector's representation space.

<img src="results/figures/news_tsne_original.png" alt="t-SNE of RoBERTa representations on the news test set" width="70%">

### 2. Prompting baseline

We converted humanizer v1.6.0 from [DaleSeo/korean-skills](https://github.com/DaleSeo/korean-skills) into a batch rewriting prompt.
Each AI text was rewritten by the model family that produced it, Qwen3-8B or EXAONE-3.5-7.8B.
All three methods received **the same 100 news articles**.

| Method | RoBERTa ASR ↑ | SCRN ASR ↑ | Semantic cosine ↑ | Collapse rate ↓ |
|---|---:|---:|---:|---:|
| Prompting baseline | 0.0% | 0.0% | 0.996 | 0.0% |
| SFT | 73.0% | 63.0% | 0.989 | 0.0% |
| SFT + DPOP | 78.0% | 66.0% | 0.989 | 1.0% |

The prompting baseline we used kept semantic similarity high but showed no detector evasion.

[Baseline specification and source](baselines/README.md) · [Six-domain report](results/reports/prompting_baseline_n100.html)

### 3. Cross-domain evaluation

We applied the SFT and DPOP generators trained on each of News, Essay, Persona, Written, Petition, and Wiki to the full test set of every target domain.
For Petition and Wiki we used the `petition512B` and `wiki512B` tracks.

| Detector | Model | Mean ASR, same domain | Mean ASR, other domains |
|---|---|---:|---:|
| RoBERTa | SFT | 45.9% | 12.2% |
| RoBERTa | DPOP | 53.7% | 15.2% |
| SCRN | SFT | 54.9% | 22.0% |
| SCRN | DPOP | 62.5% | 26.2% |

The means weight the 6 same-domain combinations and the 30 cross-domain combinations equally within each group.
DPOP raised mean ASR, but performance dropped sharply when transferring to other domains.
Some combinations also showed heavy repetition collapse, so raw ASR alone cannot show that the rewrite succeeded.

<img src="results/figures/cross_domain_heatmap.png" alt="Cross-domain DPOP ASR" width="70%">

[Full report of all 36 combinations](results/reports/cross_domain.html) · [Aggregate JSON](results/metrics/cross_domain_results.json)

### 4. Adversarial alignment

We trained D1 on the outputs of the existing G1, then trained G2 further using candidates that D1 caught.
We used **a separate news test set of 1,985 articles**; the data version and decoding settings differ from the news experiment in section 1.

| Detector | G1 ASR | G2 ASR |
|---|---:|---:|
| D0 — original detector | 93.90% | 92.64% |
| D1 — detector adapted to G1 outputs | 3.38% | 3.93% |
| CopyKiller — external evaluation | 97.03% | 97.83% |

D1 caught G1 outputs far better. The extra DPOP improved ASR slightly on D1 and CopyKiller and lowered it on D0.
CopyKiller (a Korean commercial AI-writing checker) counted a text as AI when its AI-writing score was 50% or more, and it was not used to train the generator.

<img src="results/figures/adversarial_generator_comparison.png" alt="Comparison after extra DPOP" width="70%">

[Further-training method](docs/adversarial_alignment.md) · [How to run](adversarial/README.md) · [Detailed results](results/reports/adversarial.md)

### 5. Human evaluation

For each of 50 articles we prepared four versions, Human, original AI (G0), G1, and G2, and 4 raters each judged a different version of every article.
This gives 200 judgments in total, 50 per version.

| True version | Judged as human-written |
|---|---:|
| Human | 70% |
| G0 | 68% |
| G1 | 64% |
| G2 | 58% |

G1 and G2 were judged human-written less often than the original AI text.
However, with 50 judgments per version and one rater per article and version, differences between models are hard to interpret.
This survey measured judgments about authorship; naturalness and content preservation need to be evaluated separately.

<img src="results/figures/human_evaluation_results.png" alt="Human evaluation" width="70%">

[Human evaluation report](results/reports/human_evaluation.md)

## Contribution & Limitations

**Contribution**

- We implemented an experimental pipeline that connects Korean Human–AI pair construction, Style-SFT, DPOP, and evaluation.
- A small generator of about 0.1B parameters reached high detector-evasion rates and high semantic similarity to its input.
- We built preference data from detector output scores, so optimizing the generator does not require the detector's internal architecture, parameters, or gradients.

**Limitations**

- Transfer to other domains and further training with a stronger detector had limited effect.
- Repetition collapse increased under some settings. High ASR and cosine alone cannot guarantee naturalness or factual preservation.
- We could not apply MASH's inference-time refinement. Naturalness ratings differed across LLMs, which made it hard to set a consistent criterion for judging whether post-processing improved quality.
- The human evaluation did not show improved human-likeness. More raters and direct evaluation of naturalness and content preservation are needed.

## Setup

We assume Python 3.10 or later. Training and inference need a CUDA GPU and the data and checkpoints for each stage.
Install PyTorch for your GPU first, then install the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

AI pair generation uses OpenAI-compatible API endpoints for Qwen and EXAONE.
API addresses and data and model paths are set in the config file.
The main pipeline and the adversarial experiments use different Transformers versions, so they need **separate virtual environments**.
Environment setup and commands for the adversarial experiments are in their [own guide](adversarial/README.md).

## Usage

### Repository structure

```text
pipeline/              end-to-end pipeline runner, configs, evaluation
scripts/               source data processing, SFT, DPOP, detectors, baseline
  figures/             turn aggregate results into figures
baselines/             prompting-baseline config, prompt, license
adversarial/           G1 → D1 → G2 further training and evaluation
docs/                  methodology, data, reproduction notes
results/
  reports/             final aggregate reports
  metrics/             figure inputs, sources, evaluation settings
  figures/             result figures
```

The data and model weights for training and evaluation must be prepared separately. [Data preparation](docs/data.md)

### Running the pipeline

Set the data and model paths and the Qwen and EXAONE server addresses in the config file.

```bash
cp pipeline/configs/news.example.json pipeline/configs/news.local.json

python pipeline/run.py --config pipeline/configs/news.local.json --gpu 0
```

Commands for merging data, training each stage, and evaluating checkpoints are in the [run guide](docs/reproduction.md) (in Korean).

### Result figures

Figures are generated from the aggregate numbers and reports in `results/metrics/`.

```bash
python scripts/figures/build_main_results.py
python scripts/figures/build_cross_domain.py
python scripts/figures/build_human_evaluation.py
```

All results and figure commands are listed in the [results guide](results/README.md) (in Korean).

## References

- [MASH: Evading Black-Box AI-Generated Text Detectors via Style Humanization](https://arxiv.org/abs/2601.08564)
- [KoBART](https://huggingface.co/gogamza/kobart-base-v2), [KLUE-RoBERTa](https://huggingface.co/klue/roberta-base), [KoELECTRA](https://huggingface.co/monologg/koelectra-base-v3-discriminator)
- [DaleSeo/korean-skills](https://github.com/DaleSeo/korean-skills) — source of the baseline prompt. The [MIT license notice](baselines/LICENSE.humanizer) is included.
- Data sources and tracks used: [docs/data.md](docs/data.md) (in Korean)
