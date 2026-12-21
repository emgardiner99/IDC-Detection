| role | model | accuracy | precision | recall | f1 | roc_auc | train_min |
|---|---|---|---|---|---|---|---|
| baseline | Logistic regression (color features) | 0.849 | 0.739 | 0.711 | 0.725 | 0.894 | 0.1 |
| network | CNN from scratch (augment + dropout + early stop) | 0.863 | 0.760 | 0.749 | 0.754 | 0.921 | 1.1 |
| reference | Always 'no cancer' | 0.719 | 0.000 | 0.000 | 0.000 | 0.500 | 0.0 |
