Fashion-MNIST: Dense Network vs Convolutional Network
================
Patricia Bordonaba
2023-09-06

- [1. Data](#1-data)
- [2. Models](#2-models)
  - [2.1 Dense baseline](#21-dense-baseline)
  - [2.2 Convolutional network](#22-convolutional-network)
  - [2.3 Training curves](#23-training-curves)
- [3. Test results](#3-test-results)
- [4. Figures for the README](#4-figures-for-the-readme)
- [5. Session info](#5-session-info)

A companion exercise to the tweet classifiers: image classification on
Fashion-MNIST (70,000 grayscale 28 × 28 images of clothing, 10 classes),
comparing a fully connected baseline with a three-block convolutional
network. The dataset is public and downloads automatically.

``` r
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
```

# 1. Data

60,000 training and 10,000 test images; pixel values scaled from 0–255
to 0–1.

``` r
fashion <- dataset_fashion_mnist()
x_train <- fashion$train$x / 255
x_test  <- fashion$test$x / 255
y_train <- fashion$train$y
y_test  <- fashion$test$y
class_names <- c("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                 "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
dim(x_train); dim(x_test)
```

    ## [1] 60000    28    28

    ## [1] 10000    28    28

``` r
table(factor(class_names[y_train + 1], levels = class_names))
```

    ## 
    ## T-shirt/top     Trouser    Pullover       Dress        Coat      Sandal 
    ##        6000        6000        6000        6000        6000        6000 
    ##       Shirt     Sneaker         Bag  Ankle boot 
    ##        6000        6000        6000        6000

``` r
par(mfrow = c(3, 6), mar = c(0.5, 0.5, 1.5, 0.5))
for (i in 1:18) {
  img <- t(apply(x_train[i, , ], 2, rev))
  image(img, col = gray.colors(255, start = 1, end = 0), axes = FALSE, main = class_names[y_train[i] + 1], cex.main = 0.8)
}
```

![](fashion-mnist-cnn_files/figure-gfm/examples-1.png)<!-- -->

# 2. Models

Both are trained with RMSprop and sparse categorical cross-entropy,
batch size 128, 10% of the training images held out for validation, and
early stopping on validation loss (patience 3, best weights restored).
The test set is used only at the end.

``` r
train_model <- function(model, x) {
  model %>% compile(optimizer = optimizer_rmsprop(learning_rate = 0.001),
                    loss = "sparse_categorical_crossentropy", metrics = "accuracy")
  history <- model %>% fit(
    x, y_train, epochs = 20, batch_size = 128, validation_split = 0.1, verbose = 0,
    callbacks = list(callback_early_stopping(monitor = "val_loss", patience = 3, restore_best_weights = TRUE))
  )
  list(model = model, history = history)
}
```

## 2.1 Dense baseline

Flatten → 256 ReLU → 32 ReLU → softmax (10).

``` r
dense <- keras_model_sequential(input_shape = c(28, 28)) %>%
  layer_flatten() %>%
  layer_dense(units = 256, activation = "relu") %>%
  layer_dense(units = 32, activation = "relu") %>%
  layer_dense(units = 10, activation = "softmax")
dense
```

    ## Model: "sequential"
    ## ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
    ## ┃ Layer (type)                      ┃ Output Shape             ┃       Param # ┃
    ## ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
    ## │ flatten (Flatten)                 │ (None, 784)              │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense (Dense)                     │ (None, 256)              │       200,960 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_1 (Dense)                   │ (None, 32)               │         8,224 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_2 (Dense)                   │ (None, 10)               │           330 │
    ## └───────────────────────────────────┴──────────────────────────┴───────────────┘
    ##  Total params: 209,514 (818.41 KB)
    ##  Trainable params: 209,514 (818.41 KB)
    ##  Non-trainable params: 0 (0.00 B)

``` r
dense_fit <- train_model(dense, x_train)
```

## 2.2 Convolutional network

Three convolution blocks with 32, 64 and 128 filters (3 × 3, same
padding, ReLU), each followed by 2 × 2 max pooling; dropout 0.3 →
flatten → 512 ReLU → dropout 0.5 → softmax (10).

``` r
x_train_img <- array_reshape(x_train, c(dim(x_train), 1))
x_test_img  <- array_reshape(x_test, c(dim(x_test), 1))

cnn <- keras_model_sequential(input_shape = c(28, 28, 1)) %>%
  layer_conv_2d(filters = 32, kernel_size = c(3, 3), padding = "same", activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_conv_2d(filters = 64, kernel_size = c(3, 3), padding = "same", activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_conv_2d(filters = 128, kernel_size = c(3, 3), padding = "same", activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_dropout(0.3) %>%
  layer_flatten() %>%
  layer_dense(units = 512, activation = "relu") %>%
  layer_dropout(0.5) %>%
  layer_dense(units = 10, activation = "softmax")
cnn
```

    ## Model: "sequential_1"
    ## ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
    ## ┃ Layer (type)                      ┃ Output Shape             ┃       Param # ┃
    ## ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
    ## │ conv2d (Conv2D)                   │ (None, 28, 28, 32)       │           320 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ max_pooling2d (MaxPooling2D)      │ (None, 14, 14, 32)       │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ conv2d_1 (Conv2D)                 │ (None, 14, 14, 64)       │        18,496 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ max_pooling2d_1 (MaxPooling2D)    │ (None, 7, 7, 64)         │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ conv2d_2 (Conv2D)                 │ (None, 7, 7, 128)        │        73,856 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ max_pooling2d_2 (MaxPooling2D)    │ (None, 3, 3, 128)        │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dropout (Dropout)                 │ (None, 3, 3, 128)        │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ flatten_1 (Flatten)               │ (None, 1152)             │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_3 (Dense)                   │ (None, 512)              │       590,336 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dropout_1 (Dropout)               │ (None, 512)              │             0 │
    ## ├───────────────────────────────────┼──────────────────────────┼───────────────┤
    ## │ dense_4 (Dense)                   │ (None, 10)               │         5,130 │
    ## └───────────────────────────────────┴──────────────────────────┴───────────────┘
    ##  Total params: 688,138 (2.63 MB)
    ##  Trainable params: 688,138 (2.63 MB)
    ##  Non-trainable params: 0 (0.00 B)

``` r
cnn_fit <- train_model(cnn, x_train_img)
```

## 2.3 Training curves

``` r
curves <- bind_rows(Dense = as.data.frame(dense_fit$history),
                    CNN = as.data.frame(cnn_fit$history), .id = "model") %>%
  filter(!is.na(value)) %>%  # history has empty rows for epochs skipped by early stopping
  mutate(data = recode(data, training = "train", validation = "validation"))
p_curves <- ggplot(curves, aes(epoch, value, colour = data)) +
  geom_line(linewidth = 0.8) + geom_point(size = 1) +
  facet_grid(metric ~ model, scales = "free_y") +
  scale_colour_manual(values = c(train = "steelblue", validation = "darkorange")) +
  labs(title = "Fashion-MNIST: training and validation curves", x = "Epoch", y = NULL, colour = NULL) +
  theme_minimal()
p_curves
```

![](fashion-mnist-cnn_files/figure-gfm/curves-1.png)<!-- -->

# 3. Test results

``` r
predict_class <- function(model, x) factor(class_names[max.col(predict(model, x, verbose = 0))], levels = class_names)
truth <- factor(class_names[y_test + 1], levels = class_names)
pred_dense <- predict_class(dense_fit$model, x_test)
pred_cnn   <- predict_class(cnn_fit$model, x_test_img)

tibble(Model = c("Dense", "CNN"),
       `Test accuracy` = c(accuracy_vec(truth, pred_dense), accuracy_vec(truth, pred_cnn)),
       `Macro F1` = c(f_meas_vec(truth, pred_dense, estimator = "macro"), f_meas_vec(truth, pred_cnn, estimator = "macro")),
       Parameters = c(count_params(dense_fit$model), count_params(cnn_fit$model)),
       `Epochs trained` = c(max(filter(curves, model == "Dense")$epoch), max(filter(curves, model == "CNN")$epoch))) %>%
  kable(digits = 3, format.args = list(big.mark = ","))
```

| Model | Test accuracy | Macro F1 | Parameters | Epochs trained |
|:------|--------------:|---------:|-----------:|---------------:|
| Dense |         0.867 |    0.864 |    209,514 |              8 |
| CNN   |         0.913 |    0.912 |    688,138 |             14 |

``` r
p_conf <- autoplot(conf_mat(tibble(truth = truth, pred = pred_cnn), truth = truth, estimate = pred), type = "heatmap") +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "CNN confusion matrix (test set)") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 40, hjust = 1))
p_conf
```

![](fashion-mnist-cnn_files/figure-gfm/confusion-1.png)<!-- -->

``` r
tibble(class = class_names,
       Dense = map_dbl(class_names, ~ mean(pred_dense[truth == .x] == .x)),
       CNN = map_dbl(class_names, ~ mean(pred_cnn[truth == .x] == .x))) %>%
  arrange(CNN) %>%
  kable(digits = 3, caption = "Recall by class, hardest first")
```

| class       | Dense |   CNN |
|:------------|------:|------:|
| Shirt       | 0.514 | 0.650 |
| Coat        | 0.847 | 0.870 |
| T-shirt/top | 0.899 | 0.901 |
| Pullover    | 0.804 | 0.911 |
| Dress       | 0.819 | 0.915 |
| Ankle boot  | 0.918 | 0.944 |
| Sneaker     | 0.972 | 0.982 |
| Sandal      | 0.961 | 0.983 |
| Trouser     | 0.973 | 0.987 |
| Bag         | 0.961 | 0.987 |

Recall by class, hardest first

# 4. Figures for the README

``` r
fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE)
ggsave(file.path(fig_dir, "fashion-curves.png"), p_curves, width = 9, height = 6, dpi = 150, bg = "white")
ggsave(file.path(fig_dir, "fashion-confusion.png"), p_conf, width = 7, height = 6, dpi = 150, bg = "white")
```

# 5. Session info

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
    ##  [1] generics_0.1.4     stringi_1.8.9      lattice_0.23-1     hms_1.1.4         
    ##  [5] digest_0.6.39      magrittr_2.0.5     evaluate_1.0.5     grid_4.6.1        
    ##  [9] timechange_0.4.0   RColorBrewer_1.1-3 fastmap_1.2.0      rprojroot_2.1.1   
    ## [13] jsonlite_2.0.0     Matrix_1.7-5       whisker_0.4.1      tfruns_1.5.4      
    ## [17] tensorflow_2.20.0  scales_1.4.0       textshaping_1.1.0  codetools_0.2-20  
    ## [21] cli_3.6.6          rlang_1.3.0        base64enc_0.1-6    withr_3.0.3       
    ## [25] yaml_2.3.12        otel_0.2.0         tools_4.6.1        tzdb_0.5.0        
    ## [29] zeallot_0.2.0      reticulate_1.47.0  vctrs_0.7.3        R6_2.6.1          
    ## [33] png_0.1-9          lifecycle_1.0.5    ragg_1.5.2         pkgconfig_2.0.3   
    ## [37] pillar_1.11.1      gtable_0.3.6       glue_1.8.1         Rcpp_1.1.2        
    ## [41] systemfonts_1.3.6  xfun_0.62          tidyselect_1.2.1   rstudioapi_0.19.0 
    ## [45] farver_2.1.2       htmltools_0.5.9    labeling_0.4.3     rmarkdown_2.32    
    ## [49] dotty_0.1.0        compiler_4.6.1     S7_0.2.2
