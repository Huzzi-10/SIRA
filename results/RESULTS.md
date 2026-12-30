# SIRA results (sira v1.1 (2026-12-26))

Train 8000 generated sentences, 98 min, errors: none

## Same phrases, n = 500

| Model | Whole rule right % (95% CI) | Slot F1 % | Event % | Alerts missed % | False alerts % |
|---|---|---|---|---|---|
| Keyword rules | 60.4 (55.8 to 64.6) | 85.8 | 81.0 | 18.1 | 3.9 |
| TF-IDF + SVM | 83.8 (80.6 to 87.0) | 94.2 | 100.0 | 3.5 | 3.5 |
| XLM-R, slot heads | 99.2 (98.4 to 99.8) | 99.8 | 99.8 | 0.4 | 0.0 |
| SIRA-mini | 93.8 (91.6 to 95.6) | 98.3 | 99.8 | 1.2 | 1.8 |
| SIRA-mini, more data | 99.4 (98.6 to 100.0) | 99.9 | 100.0 | 0.0 | 0.3 |
| Qwen3-4B, no training | 7.8 (5.4 to 10.4) | 56.3 | 76.2 | 66.3 | 3.2 |
| Qwen3-4B, 8 examples | 27.8 (24.0 to 31.6) | 73.8 | 84.6 | 52.4 | 2.5 |
| Qwen3-0.6B + LoRA | 98.0 (96.6 to 99.2) | 99.5 | 100.0 | 0.3 | 0.8 |
| Qwen3-4B + LoRA (SIRA) | 98.8 (97.8 to 99.6) | 99.6 | 99.8 | 0.0 | 0.3 |

## New wording, n = 500

| Model | Whole rule right % (95% CI) | Slot F1 % | Event % | Alerts missed % | False alerts % |
|---|---|---|---|---|---|
| Keyword rules | 28.4 (24.4 to 32.4) | 73.9 | 52.6 | 47.5 | 4.3 |
| TF-IDF + SVM | 51.6 (47.2 to 56.0) | 84.9 | 85.4 | 31.5 | 4.7 |
| XLM-R, slot heads | 82.0 (78.4 to 85.2) | 94.6 | 88.4 | 17.1 | 0.7 |
| SIRA-mini | 37.2 (33.0 to 41.4) | 71.0 | 54.2 | 56.3 | 4.5 |
| SIRA-mini, more data | 44.2 (40.0 to 48.8) | 78.0 | 58.8 | 49.9 | 3.4 |
| Qwen3-4B, no training | 9.2 (6.8 to 11.6) | 52.4 | 65.6 | 71.9 | 1.9 |
| Qwen3-4B, 8 examples | 28.6 (24.6 to 32.6) | 70.4 | 75.8 | 58.7 | 2.3 |
| Qwen3-0.6B + LoRA | 65.2 (61.0 to 69.4) | 88.4 | 76.0 | 33.8 | 1.2 |
| Qwen3-4B + LoRA (SIRA) | 81.2 (77.6 to 84.6) | 93.8 | 89.6 | 15.2 | 0.7 |

## Free writing, n = 215

| Model | Whole rule right % (95% CI) | Slot F1 % | Event % | Alerts missed % | False alerts % |
|---|---|---|---|---|---|
| Keyword rules | 49.8 (43.2 to 56.7) | 82.5 | 74.0 | 26.2 | 5.0 |
| TF-IDF + SVM | 68.4 (62.3 to 74.4) | 88.6 | 91.2 | 18.7 | 2.7 |
| XLM-R, slot heads | 83.7 (78.6 to 88.4) | 95.1 | 91.6 | 8.6 | 1.6 |
| SIRA-mini | 42.3 (35.8 to 48.8) | 76.1 | 64.7 | 42.4 | 4.6 |
| SIRA-mini, more data | 42.3 (35.3 to 48.8) | 77.5 | 67.4 | 37.1 | 5.4 |
| Qwen3-4B, no training | 11.2 (7.0 to 15.8) | 53.6 | 71.2 | 70.6 | 1.8 |
| Qwen3-4B, 8 examples | 29.3 (23.3 to 34.9) | 72.4 | 82.3 | 58.0 | 3.5 |
| Qwen3-0.6B + LoRA | 66.5 (60.5 to 72.6) | 90.9 | 80.9 | 24.2 | 2.8 |
| Qwen3-4B + LoRA (SIRA) | 87.9 (83.7 to 92.1) | 96.6 | 93.5 | 9.2 | 0.4 |
