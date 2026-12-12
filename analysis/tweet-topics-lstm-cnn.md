Tweet Topic Classification: LSTM vs 1D CNN
================
Patricia Bordonaba
2023-09-06

- [0. Libraries](#0-libraries)
- [1. Data](#1-data)
- [2. Cleaning](#2-cleaning)
- [3. Text to sequences](#3-text-to-sequences)
- [4. Models](#4-models)
  - [4.1 LSTM](#41-lstm)
  - [4.2 1D CNN](#42-1d-cnn)
  - [4.3 Training curves](#43-training-curves)
- [5. Test results](#5-test-results)
- [6. New tweets](#6-new-tweets)
- [7. Figures for the README](#7-figures-for-the-readme)
- [8. Session info](#8-session-info)

Tweets from five Spanish accounts, one per topic (cryptocurrency,
sports, nutrition, film and Madrid tourism), classified by two neural
networks trained on exactly the same data: a recurrent network (LSTM)
and a 1D convolutional network. Both learn their word embeddings from
scratch.

**Data:** `data/train_data.csv` and `data/test_data.csv`, not included
in the repository (see `data/README.md`).

**How to run:** `keras3` sets up its own Python environment with
TensorFlow the first time it runs (reticulate 1.41 or later). Training
runs on CPU in a few minutes.

# 0. Libraries

``` r
# TensorFlow and R packages can each bring their own OpenMP runtime on macOS; allow both
Sys.setenv(KMP_DUPLICATE_LIB_OK = "TRUE")
reticulate::py_require("tensorflow")

suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
  library(knitr)
  library(yardstick)
  library(keras3)
})

set_random_seed(42)
topics <- c("cryptocurrency", "sports", "nutrition", "film", "madrid_tourism")
```

# 1. Data

``` r
train_raw <- read_csv(here("data", "train_data.csv"), show_col_types = FALSE)
test_raw  <- read_csv(here("data", "test_data.csv"), show_col_types = FALSE)
c(train = nrow(train_raw), test = nrow(test_raw))
```

    ## train  test 
    ##  3459   350

Each account becomes a topic label. Accounts are sorted alphabetically
(CriptoInfo, DeportesCuatro, Nutricion, SensaCine, Visita_Madrid), so
the labels follow that order.

``` r
account_topic <- c(CriptoInfo = "cryptocurrency", DeportesCuatro = "sports", Nutricion = "nutrition",
                   SensaCine = "film", Visita_Madrid = "madrid_tourism")
label_topics <- function(df) {
  df %>% mutate(topic = factor(account_topic[screen_name], levels = topics)) %>% select(text, topic)
}
train_raw <- label_topics(train_raw)
test_raw  <- label_topics(test_raw)
count(train_raw, topic)
```

    ## # A tibble: 5 × 2
    ##   topic              n
    ##   <fct>          <int>
    ## 1 cryptocurrency   755
    ## 2 sports           872
    ## 3 nutrition        297
    ## 4 film             778
    ## 5 madrid_tourism   757

# 2. Cleaning

Lower case; HTML-style emoji codes, URLs, hashtags, digits and
punctuation removed; accents stripped; single letters and Spanish stop
words (`stopwords-iso`) dropped. Hashtags are removed on purpose:
several are account-specific (for example `#LoMásCurioso`) and would let
the model recognise the account rather than the topic.

``` r
stop_es <- stopwords::stopwords("es", source = "stopwords-iso") %>%
  stringi::stri_trans_general("Latin-ASCII") %>% unique()

clean_tweet <- function(text) {
  text %>%
    str_to_lower() %>%
    str_replace_all("<.*?>", " ") %>%                    # emoji codes such as <U+0001F525>
    str_replace_all("http\\S+", " ") %>%
    str_replace_all("#\\S+", " ") %>%
    stringi::stri_trans_general("Latin-ASCII") %>%       # á -> a, ñ -> n
    str_replace_all("[^a-z]+", " ") %>%                  # digits, punctuation, symbols
    str_replace_all("\\b[a-z]\\b", " ") %>%
    str_split("\\s+") %>%
    map_chr(~ paste(setdiff_keep_order(.x, stop_es), collapse = " ")) %>%
    str_squish()
}
setdiff_keep_order <- function(words, drop) words[!(words %in% drop) & words != ""]

train <- train_raw %>% mutate(text = clean_tweet(text)) %>% filter(text != "") %>% distinct(text, .keep_all = TRUE)
test  <- test_raw  %>% mutate(text = clean_tweet(text)) %>% filter(text != "") %>% distinct(text, .keep_all = TRUE) %>%
  filter(!(text %in% train$text))   # no tweet appears in both sets

c(train = nrow(train), test = nrow(test))
```

    ## train  test 
    ##  2602   241

``` r
head(train$text, 5)
```

    ## [1] "lujoso regalo alpine fernando alonso"                       
    ## [2] "principales caracteristicas coche formula"                  
    ## [3] "fiesta sorpresa albiceleste messi cumpleanos"               
    ## [4] "jugadas futbol patentadas ruleta zidane elastica ronaldinho"
    ## [5] "amoroso detalle cristiano ronaldo georgina eurocopa"

``` r
bind_rows(train = train, test = test, .id = "set") %>%
  count(set, topic) %>%
  group_by(set) %>% mutate(share = n / sum(n)) %>%
  ggplot(aes(topic, share, fill = set)) +
  geom_col(position = "dodge") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c(test = "grey60", train = "steelblue")) +
  labs(title = "Tweets per topic", x = NULL, y = NULL, fill = NULL) +
  theme_minimal()
```

![](tweet-topics-lstm-cnn_files/figure-gfm/class-balance-1.png)<!-- -->

Nutrition has about a third as many tweets as the other topics. The test
set keeps the natural proportions; macro F1 is reported next to accuracy
so the small class counts as much as the others.

# 3. Text to sequences

A `TextVectorization` layer learns the vocabulary from the training
tweets only (5,000 most frequent words) and turns each tweet into a
sequence of 40 word ids, padded with zeros.

``` r
MAX_TOKENS <- 5000
SEQ_LEN    <- 40
EMBED_DIM  <- 100

vectorizer <- layer_text_vectorization(max_tokens = MAX_TOKENS, output_sequence_length = SEQ_LEN)
adapt(vectorizer, train$text)

set.seed(42)
train <- train[sample(nrow(train)), ]   # shuffle so the validation split mixes all topics

x_train <- as.array(vectorizer(train$text))
x_test  <- as.array(vectorizer(test$text))
y_train <- as.integer(train$topic) - 1L
y_test  <- as.integer(test$topic) - 1L

length(get_vocabulary(vectorizer))
```

    ## [1] 5000

``` r
quantile(rowSums(x_train > 0), c(0.5, 0.9, 0.99))   # words per tweet after cleaning
```

    ##   50%   90%   99% 
    ##  9.00 19.00 34.99

# 4. Models

Both models end in a softmax over the five topics and are trained the
same way: Adam, sparse categorical cross-entropy, batch size 64, 20% of
the training tweets held out for validation, and early stopping on
validation loss (patience 3, best weights restored). The test set is
only used at the end.

``` r
train_model <- function(model) {
  model %>% compile(optimizer = "adam", loss = "sparse_categorical_crossentropy", metrics = "accuracy")
  history <- model %>% fit(
    x_train, y_train,
    epochs = 30, batch_size = 64, validation_split = 0.2, verbose = 0,
    callbacks = list(callback_early_stopping(monitor = "val_loss", patience = 3, restore_best_weights = TRUE))
  )
  list(model = model, history = history)
}
```

## 4.1 LSTM

Embedding (100 dimensions) → LSTM with 128 units (dropout and recurrent
dropout 0.2) → dense layer of 64 ReLU units with L2 regularisation
(0.01) → softmax.

``` r
lstm <- keras_model_sequential(input_shape = c(SEQ_LEN)) %>%
  layer_embedding(input_dim = MAX_TOKENS, output_dim = EMBED_DIM, mask_zero = TRUE) %>%
  layer_lstm(units = 128, dropout = 0.2, recurrent_dropout = 0.2) %>%
  layer_dense(units = 64, activation = "relu", kernel_regularizer = regularizer_l2(0.01)) %>%
  layer_dense(units = length(topics), activation = "softmax")
lstm
```

    ## Model: "sequential"
    ## ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
    ## ┃ Layer (type)                      ┃ Output Shape             ┃       Param # ┃
    ## ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
    ## │ embedding (Embedding)             │ (None, 40, 100)          │       500,000 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ lstm (LSTM)                       │ (None, 128)              │       117,248 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense (Dense)                     │ (None, 64)               │         8,256 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_1 (Dense)                   │ (None, 5)                │           325 │
    ## └───────────────────────────────────┴──────────────────────────┴───────────────┘
    ##  Total params: 625,829 (2.39 MB)
    ##  Trainable params: 625,829 (2.39 MB)
    ##  Non-trainable params: 0 (0.00 B)

``` r
lstm_fit <- train_model(lstm)
```

## 4.2 1D CNN

Embedding (100 dimensions) → 128 convolution filters of width 5 (ReLU) →
max pooling (4) → flatten → dense layer of 32 ReLU units with L2
regularisation (0.01) → softmax.

``` r
cnn <- keras_model_sequential(input_shape = c(SEQ_LEN)) %>%
  layer_embedding(input_dim = MAX_TOKENS, output_dim = EMBED_DIM) %>%
  layer_conv_1d(filters = 128, kernel_size = 5, activation = "relu") %>%
  layer_max_pooling_1d(pool_size = 4) %>%
  layer_flatten() %>%
  layer_dense(units = 32, activation = "relu", kernel_regularizer = regularizer_l2(0.01)) %>%
  layer_dense(units = length(topics), activation = "softmax")
cnn
```

    ## Model: "sequential_1"
    ## ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
    ## ┃ Layer (type)                      ┃ Output Shape             ┃       Param # ┃
    ## ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
    ## │ embedding_1 (Embedding)           │ (None, 40, 100)          │       500,000 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ conv1d (Conv1D)                   │ (None, 36, 128)          │        64,128 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ max_pooling1d (MaxPooling1D)      │ (None, 9, 128)           │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ flatten (Flatten)                 │ (None, 1152)             │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_2 (Dense)                   │ (None, 32)               │        36,896 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_3 (Dense)                   │ (None, 5)                │           165 │
    ## └───────────────────────────────────┴──────────────────────────┴───────────────┘
    ##  Total params: 601,189 (2.29 MB)
    ##  Trainable params: 601,189 (2.29 MB)
    ##  Non-trainable params: 0 (0.00 B)

``` r
cnn_fit <- train_model(cnn)
```

## 4.3 Training curves

``` r
curves <- bind_rows(
  LSTM = as.data.frame(lstm_fit$history),
  `1D CNN` = as.data.frame(cnn_fit$history),
  .id = "model"
) %>%
  filter(!is.na(value)) %>%  # history has empty rows for epochs skipped by early stopping
  mutate(data = recode(data, training = "train", validation = "validation"))

p_curves <- ggplot(curves, aes(epoch, value, colour = data)) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1) +
  facet_grid(metric ~ model, scales = "free_y") +
  scale_colour_manual(values = c(train = "steelblue", validation = "darkorange")) +
  labs(title = "Training and validation curves", x = "Epoch", y = NULL, colour = NULL) +
  theme_minimal()
p_curves
```

![](tweet-topics-lstm-cnn_files/figure-gfm/curves-1.png)<!-- -->

``` r
curves %>% group_by(model) %>% summarise(epochs_trained = max(epoch))
```

    ## # A tibble: 2 × 2
    ##   model  epochs_trained
    ##   <chr>           <int>
    ## 1 1D CNN             28
    ## 2 LSTM               12

# 5. Test results

``` r
predict_topics <- function(model, x) {
  factor(topics[max.col(predict(model, x, verbose = 0))], levels = topics)
}
results <- tibble(
  truth  = test$topic,
  LSTM   = predict_topics(lstm_fit$model, x_test),
  `1D CNN` = predict_topics(cnn_fit$model, x_test)
)

test_metrics <- map_dfr(c("LSTM", "1D CNN"), function(m) {
  tibble(
    Model = m,
    Accuracy = accuracy_vec(results$truth, results[[m]]),
    `Macro F1` = f_meas_vec(results$truth, results[[m]], estimator = "macro"),
    `Epochs trained` = max(filter(curves, model == m)$epoch)
  )
})
kable(test_metrics, digits = 3)
```

| Model  | Accuracy | Macro F1 | Epochs trained |
|:-------|---------:|---------:|---------------:|
| LSTM   |    0.855 |    0.798 |             12 |
| 1D CNN |    0.834 |    0.774 |             28 |

``` r
map_dfr(c("LSTM", "1D CNN"), function(m) {
  tibble(Model = m, topic = topics,
         Recall = map_dbl(topics, ~ mean(results[[m]][results$truth == .x] == .x)))
}) %>%
  pivot_wider(names_from = Model, values_from = Recall) %>%
  kable(digits = 3, caption = "Recall by topic")
```

| topic          |  LSTM | 1D CNN |
|:---------------|------:|-------:|
| cryptocurrency | 0.737 |  0.658 |
| sports         | 0.976 |  0.893 |
| nutrition      | 0.686 |  0.829 |
| film           | 0.562 |  0.688 |
| madrid_tourism | 0.926 |  0.897 |

Recall by topic

``` r
plot_confusion <- function(m) {
  autoplot(conf_mat(results, truth = truth, estimate = !!sym(m)), type = "heatmap") +
    scale_fill_gradient(low = "white", high = "steelblue") +
    labs(title = m) +
    theme(legend.position = "none", axis.text.x = element_text(angle = 30, hjust = 1))
}
p_conf_lstm <- plot_confusion("LSTM")
p_conf_cnn  <- plot_confusion("1D CNN")
p_conf_lstm
```

![](tweet-topics-lstm-cnn_files/figure-gfm/confusion-1.png)<!-- -->

``` r
p_conf_cnn
```

![](tweet-topics-lstm-cnn_files/figure-gfm/confusion-2.png)<!-- -->

# 6. New tweets

Six made-up tweets, cleaned the same way.

``` r
new_tweets <- c(
  "Me gustaría ir a ver una película al cine de verano que hay en Plaza España",
  "Otro año más el Barcelona en competiciones europeas quedará eliminado",
  "He comprado entradas para ver el musical de Aladdin",
  "Para mejorar mi salud, como dos piezas de fruta en el desayuno",
  "Antes del Amanecer es la película que mejor explica qué significa enamorarse",
  "Las criptomonedas siguen enganchando a los adolescentes"
)
x_new <- as.array(vectorizer(clean_tweet(new_tweets)))
tibble(tweet = new_tweets,
       LSTM = predict_topics(lstm_fit$model, x_new),
       `1D CNN` = predict_topics(cnn_fit$model, x_new)) %>%
  kable()
```

| tweet | LSTM | 1D CNN |
|:---|:---|:---|
| Me gustaría ir a ver una película al cine de verano que hay en Plaza España | film | film |
| Otro año más el Barcelona en competiciones europeas quedará eliminado | sports | sports |
| He comprado entradas para ver el musical de Aladdin | sports | film |
| Para mejorar mi salud, como dos piezas de fruta en el desayuno | sports | cryptocurrency |
| Antes del Amanecer es la película que mejor explica qué significa enamorarse | film | nutrition |
| Las criptomonedas siguen enganchando a los adolescentes | film | nutrition |

# 7. Figures for the README

``` r
fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE)
save_fig <- function(plot, file, width = 8, height = 5) {
  ggsave(file.path(fig_dir, file), plot, width = width, height = height, dpi = 150, bg = "white")
}
save_fig(p_curves, "training-curves.png", width = 9, height = 6)
save_fig(p_conf_lstm, "confusion-lstm.png", width = 6, height = 5)
save_fig(p_conf_cnn, "confusion-cnn.png", width = 6, height = 5)
```

# 8. Session info

``` r
sessionInfo()
```

    ## R version 4.6.1 (2026-06-24)
    ## Platform: aarch64-apple-darwin23
    ## Running under: macOS Golden Gate 27.2.1
    ## 
    ## Matrix products: default
    ## BLAS:   /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRblas.0.dylib 
    ## LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1
    ## 
    ## locale:
    ## [1] en_US.UTF-8/en_US.UTF-8/en_US.UTF-8/C/en_US.UTF-8/en_US.UTF-8
    ## 
    ## time zone: Europe/Madrid
    ## tzcode source: internal
    ## 
    ## attached base packages:
    ## [1] stats     graphics  grDevices utils     datasets  methods   base     
    ## 
    ## other attached packages:
    ##  [1] keras3_1.5.1    yardstick_1.5.0 knitr_1.52      lubridate_1.9.5
    ##  [5] forcats_1.0.1   stringr_1.6.0   dplyr_1.2.1     purrr_1.2.2    
    ##  [9] readr_2.2.0     tidyr_1.3.2     tibble_3.3.1    ggplot2_4.0.3  
    ## [13] tidyverse_2.0.0 here_1.0.2     
    ## 
    ## loaded via a namespace (and not attached):
    ##  [1] utf8_1.2.6         generics_0.1.4     stringi_1.8.9      lattice_0.23-1    
    ##  [5] hms_1.1.4          digest_0.6.39      magrittr_2.0.5     evaluate_1.0.5    
    ##  [9] grid_4.6.1         timechange_0.4.0   RColorBrewer_1.1-3 fastmap_1.2.0     
    ## [13] rprojroot_2.1.1    jsonlite_2.0.0     Matrix_1.7-5       whisker_0.4.1     
    ## [17] tfruns_1.5.4       stopwords_2.3      tensorflow_2.20.0  scales_1.4.0      
    ## [21] textshaping_1.1.0  codetools_0.2-20   cli_3.6.6          crayon_1.5.3      
    ## [25] rlang_1.3.0        bit64_4.8.6        base64enc_0.1-6    withr_3.0.3       
    ## [29] yaml_2.3.12        otel_0.2.0         parallel_4.6.1     tools_4.6.1       
    ## [33] tzdb_0.5.0         zeallot_0.2.0      reticulate_1.47.0  vctrs_0.7.3       
    ## [37] R6_2.6.1           png_0.1-9          lifecycle_1.0.5    bit_4.6.0         
    ## [41] vroom_1.7.1        ragg_1.5.2         pkgconfig_2.0.3    pillar_1.11.1     
    ## [45] gtable_0.3.6       glue_1.8.1         Rcpp_1.1.2         systemfonts_1.3.6 
    ## [49] xfun_0.62          tidyselect_1.2.1   rstudioapi_0.19.0  farver_2.1.2      
    ## [53] htmltools_0.5.9    labeling_0.4.3     rmarkdown_2.32     dotty_0.1.0       
    ## [57] compiler_4.6.1     S7_0.2.2
