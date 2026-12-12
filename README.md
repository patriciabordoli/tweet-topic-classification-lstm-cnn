# Tweet topic classification: LSTM vs 1D CNN

Two neural networks, a recurrent one (LSTM) and a 1D convolutional one, trained on the same tweets to tell five topics apart, plus a convolutional network on Fashion-MNIST images. Built in R with Keras 3 on TensorFlow.

**Key result:** TODO

![Training and validation curves](figures/training-curves.png)

## Data

| Dataset | Content |
| --- | --- |
| Topic tweets | 3,809 Spanish tweets from five accounts, one per topic: cryptocurrency, sports, nutrition, film, Madrid tourism |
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
| Tweet topics | LSTM | TODO | TODO |
| Tweet topics | 1D CNN | TODO | TODO |
| Fashion-MNIST | Dense | TODO | TODO |
| Fashion-MNIST | 2D CNN | TODO | TODO |

TODO: which topics get confused.

![1D CNN confusion matrix](figures/confusion-cnn.png)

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

- Embeddings are learned from scratch on about 3,000 tweets; pretrained Spanish embeddings or a fine-tuned transformer would likely do better on the small nutrition class.
- Next: port the training loop to PyTorch and log runs to Weights & Biases.

## Repository layout

```
analysis/   R Markdown sources and rendered reports (.md)
figures/    training curves and confusion matrices
data/       data description only
```

---
Project completed in 2023 · More work at [github.com/patriciabordoli](https://github.com/patriciabordoli)
