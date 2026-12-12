# Tweet topic classification: LSTM vs 1D CNN

Two neural networks, a recurrent one (LSTM) and a 1D convolutional one, trained on the same tweets to tell five topics apart, plus a convolutional network on Fashion-MNIST images. Built in R with Keras 3 on TensorFlow.

**Key result:** the LSTM classifies five tweet topics with **85.5% test accuracy** (macro F1 0.80), ahead of the 1D CNN (83.4%, 0.77). On Fashion-MNIST, a small CNN beats a dense network of a third its size, 91.3% vs 86.7%.

![Training and validation curves](figures/training-curves.png)

## Data

| Dataset | Content |
| --- | --- |
| Topic tweets | 3,809 Spanish tweets from five accounts, one per topic: cryptocurrency, sports, nutrition, film, Madrid tourism; 2,843 left after cleaning and removing duplicates (2,602 train, 241 test) |
| Fashion-MNIST | 70,000 grayscale images of clothing, 10 classes (public, downloaded by `keras3`) |

The tweet dataset is not mine to redistribute, so it is not included here. See [`data/README.md`](data/README.md).

## What I did

**Text pipeline**
- Cleaned tweets (URLs, emoji codes, digits, accents, stop words) and removed hashtags, which often identify the account rather than the topic.
- Removed duplicates and any test tweet also present in the training set.
- Learned the vocabulary on the training tweets only (`TextVectorization`, 5,000 words, sequences of 40 tokens).

**Models** (same data, same training loop: Adam, batch 64, 20% validation split, early stopping on validation loss with best weights restored)

| Model | Architecture | Regularisation |
| --- | --- | --- |
| LSTM | Embedding(100) → LSTM(128) → Dense(64, ReLU) → Softmax(5) | Dropout and recurrent dropout 0.2, L2 0.01 |
| 1D CNN | Embedding(100) → Conv1D(128, k=5) → MaxPool(4) → Dense(32, ReLU) → Softmax(5) | L2 0.01 |
| Dense (Fashion-MNIST) | Flatten → Dense(256) → Dense(32) → Softmax(10) | — |
| 2D CNN (Fashion-MNIST) | 3 × [Conv2D(3×3) → MaxPool] with 32/64/128 filters → Dense(512) → Softmax(10) | Dropout 0.3 and 0.5 |

## Results

Held-out test sets; the tweet test set keeps the natural class proportions.

| Task | Model | Test accuracy | Macro F1 |
| --- | --- | --- | --- |
| Tweet topics | LSTM | **0.855** | **0.798** |
| Tweet topics | 1D CNN | 0.834 | 0.774 |
| Fashion-MNIST | Dense | 0.867 | 0.864 |
| Fashion-MNIST | 2D CNN | **0.913** | **0.912** |

Recall by topic on the tweet test set:

| Topic | LSTM | 1D CNN |
| --- | --- | --- |
| Sports | 0.98 | 0.89 |
| Madrid tourism | 0.93 | 0.90 |
| Cryptocurrency | 0.74 | 0.66 |
| Nutrition | 0.69 | 0.83 |
| Film | 0.56 | 0.69 |

- Sports and Madrid tourism are easy for both models: their vocabulary (teams, places) is distinctive.
- The most common mix-up is cryptocurrency tweets labelled as nutrition (5 with the LSTM, 7 with the 1D CNN).
- The LSTM leans towards sports, the largest class: 12 of its 35 errors are tweets wrongly labelled as sports. The 1D CNN spreads its errors more evenly and does better on the small nutrition and film classes.
- Film has only 16 test tweets left after removing duplicates, so its recall is noisy.
- Early stopping worked as intended: the LSTM stopped after 12 epochs and the 1D CNN after 28 (best weights restored). On Fashion-MNIST, the dense network stopped after 8 epochs and the CNN after 14.
- On Fashion-MNIST the hardest class is shirt (recall 0.65 with the CNN, 0.51 with the dense network), which is confused with T-shirt, pullover and coat.

![LSTM confusion matrix](figures/confusion-lstm.png)

## Stack

R · keras3 / TensorFlow · tidyverse · stringi · stopwords · yardstick · ggplot2

## Reproduce

```r
# place data/train_data.csv and data/test_data.csv first
rmarkdown::render("analysis/tweet-topics-lstm-cnn.Rmd", output_format = "github_document")
rmarkdown::render("analysis/fashion-mnist-cnn.Rmd", output_format = "github_document")
```

`keras3` creates its own Python environment with TensorFlow on first use (via `reticulate::py_require()`, reticulate ≥ 1.41). Everything runs on CPU in a few minutes.

## Limitations and next steps

- Embeddings are learned from scratch on about 2,600 tweets; pretrained Spanish embeddings or a fine-tuned transformer would likely do better on the small nutrition and film classes.
- On six new tweets written by hand, each model gets only about half right. The models learned each account's style and vocabulary more than the topic itself, which a test set drawn from the same accounts does not reveal.
- Next: port the training loop to PyTorch and log runs to Weights & Biases.

## Repository layout

```
analysis/   R Markdown sources and rendered reports (.md)
figures/    training curves and confusion matrices
data/       data description only
```

---
Project completed in 2023 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
