# SIRA: Semantic Interpretation of Rules for Alerts

**Understanding Urdu and Roman Urdu commands for smart camera alerts using large language models.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LoRA-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Base_model-Qwen3--4B-6f42c1)
![Languages](https://img.shields.io/badge/Languages-Urdu_%7C_Roman_Urdu_%7C_English-17806F)
![License](https://img.shields.io/badge/License-Apache_2.0-green)

![SIRA browser demo](docs/demo.png)

A shop owner writes one sentence in Roman Urdu, Urdu or English. SIRA turns it into a rule that a camera system can follow.

> "raat 11 se subah 4 tak agar koi bhi nazar aye whatsapp kr dena"
>
> event: enter, from: 23:00, to: 04:00, notify: whatsapp

A rule has nine slots: `event`, `place`, `from`, `to`, `day`, `seconds`, `more_than`, `except`, `notify`. SIRA is Qwen3-4B fine-tuned with LoRA on 8,000 generated sentences.

## Key features

- **Three languages:** Roman Urdu with free spelling, Urdu script and English
- **Exact rules:** the output is JSON with fixed slots, checked before use
- **Knows its limits:** it asks back when something is missing and refuses what a camera cannot do
- **Fair comparison:** nine systems tested on the same 1,215 sentences
- **Light training:** the LoRA weights are 11 MB and train on one free GPU

## How it works

```mermaid
flowchart LR
    S[Sentence in Urdu, Roman Urdu or English] --> Q[Qwen3-4B + LoRA]
    Q --> J[Rule as JSON, nine slots]
    J --> C[Checker: only allowed slots and values]
    C --> A[Camera rule]
    C -->|something missing| B[Ask the owner]
```

## Results

![Whole rule right, all systems](results/figures/fig1_exact_match.png)

Share of sentences where the whole rule is right (all nine slots):

| System | Known phrases (500) | New wording (500) | Free writing (215) |
|---|---|---|---|
| Keyword rules | 60.4% | 28.4% | 49.8% |
| TF-IDF + SVM | 83.8% | 51.6% | 68.4% |
| Small network (SIRA-mini) | 93.8% | 37.2% | 42.3% |
| XLM-R | 99.2% | 82.0% | 83.7% |
| Qwen3-4B, no training | 7.8% | 9.2% | 11.2% |
| Qwen3-4B, 8 examples | 27.8% | 28.6% | 29.3% |
| Qwen3-0.6B + LoRA | 98.0% | 65.2% | 66.5% |
| **SIRA (Qwen3-4B + LoRA)** | **98.8%** | **81.2%** | **87.9%** |

On free writing, in a simulation of the camera, SIRA missed 9.2% of the alerts and gave 0.4% false alerts. The difference between SIRA and XLM-R on free writing is not statistically significant (p = 0.19). All numbers with confidence intervals are in [results/RESULTS.md](results/RESULTS.md).

## Quick start

Download a page and open it in Chrome or Edge. Nothing has to be installed.

- [demo/SIRA_Demo.html](demo/SIRA_Demo.html): write a sentence, see the rule and a simulated shop map
- [demo/SIRA_Live_Camera.html](demo/SIRA_Live_Camera.html) (38 MB): the same with your webcam or a video

Both pages use a small 0.8 MB network that runs in the browser, not the 4B model from the table. It was trained later on wider phrase lists, so its answers do not match the "SIRA-mini" row. The camera page finds objects with Google's EfficientDet-Lite0 and knows some extra kinds of rules that were not part of the tests.

## Training

Open a new Kaggle notebook, choose GPU T4 and Internet on, paste `sira_kaggle.py` in one cell and run it. No dataset has to be added. The full run took 98 minutes and saves the weights, tables and figures in one ZIP file.

## Project structure

| Path | What it is |
|---|---|
| `sira_kaggle.py` | Data, all nine systems, training and testing in one file |
| `data/` | The three test sets and a 300 sentence sample of the training set (the code makes the full set again) |
| `weights/` | LoRA weights of the 4B and 0.6B models, and the small network |
| `results/` | Tables, figures and all predictions |
| `demo/` | Two browser demos |

## Limitations

- The training sentences are made by a program from phrase lists.
- The phrase lists and the 215 free sentences were written with the help of an AI assistant. They were not collected from real shop owners.
- Missed and false alerts come from a simulation, not from a real shop.

## License

Code: [Apache License 2.0](LICENSE). Qwen3, XLM-R and EfficientDet-Lite0 belong to their own authors.
