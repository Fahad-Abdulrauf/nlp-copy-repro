| Measurement | Ours |
|---|---|
| Phone book, 100 entries, exact match (Pythia vs Mamba, ~1.4B) | pythia-1.4b 0.93, mamba-1.4b 0.01 |
| Phone book, 100 entries: smallest Pythia vs biggest Mamba | pythia-410m 0.77, mamba-2.8b 0.22 |
| Phone book, 100 entries, ~2.8B | pythia-2.8b 0.99, mamba-2.8b 0.22, mamba2-2.7b 0.73, transformerpp-2.7b 0.99, mamba2attn-2.7b 0.99 |
| C4 copy, 300 tokens, exact match, ~1.4B | pythia-1.4b 0.93, mamba-1.4b 0.23, mamba2-1.3b 0.75 |
| C4 copy, 300 tokens, exact match, ~2.8B | pythia-2.8b 0.97, mamba-2.8b 0.46, mamba2-2.7b 0.93, transformerpp-2.7b 0.98, mamba2attn-2.7b 0.97 |
| Shuffled C4 (token shuffle), 200 tokens, ~1.4B: standard -> random | pythia-1.4b 0.96 -> 0.83, mamba-1.4b 0.46 -> 0.00, mamba2-1.3b 0.93 -> 0.71 |
| Shuffled C4 (word shuffle), 200 tokens, ~1.4B | pythia-1.4b 0.95, mamba-1.4b 0.03, mamba2-1.3b 0.75 |
| SQuAD F1, short (40-120) -> long (340-420) paragraphs: pythia-2.8b | 0.39 -> 0.37 |
| SQuAD F1, short (40-120) -> long (340-420) paragraphs: mamba-2.8b | 0.32 -> 0.14 |
| SQuAD F1, short (40-120) -> long (340-420) paragraphs: mamba2-2.7b | 0.42 -> 0.27 |
| SQuAD F1, short (40-120) -> long (340-420) paragraphs: transformerpp-2.7b | 0.50 -> 0.37 |
| SQuAD F1, short (40-120) -> long (340-420) paragraphs: mamba2attn-2.7b | 0.45 -> 0.28 |
| Prompt variants, 100 entries, pythia-1.4b: worst / best | zero_shot 0.86 / query_first 0.98 |
| Prompt variants, 100 entries, mamba-1.4b: worst / best | standard 0.01 / query_first 0.02 |
| Prompt variants, 100 entries, mamba2-1.3b: worst / best | sep_is 0.05 / query_first 0.65 |
| C4 300 tokens, pythia-1.4b: exact match / char_acc / char_sim / prefix_frac | 0.93 / 0.96 / 0.99 / 0.95 |
| C4 300 tokens, mamba-1.4b: exact match / char_acc / char_sim / prefix_frac | 0.23 / 0.51 / 0.79 / 0.45 |
| C4 300 tokens, mamba2-1.3b: exact match / char_acc / char_sim / prefix_frac | 0.75 / 0.85 / 0.96 / 0.84 |
