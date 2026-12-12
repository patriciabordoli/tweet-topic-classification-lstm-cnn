# Data

The tweet data is not included in this repository because it is not mine to redistribute. To run the analysis, place the two files here:

```
data/train_data.csv
data/test_data.csv
```

Both have the same two columns:

| Column | Type | Description |
| --- | --- | --- |
| `text` | character | Tweet text in Spanish, as published (URLs, hashtags and emoji codes such as `<U+0001F525>` included) |
| `screen_name` | character | Account that posted it, used as the topic label |

| Account | Topic | Train | Test |
| --- | --- | --- | --- |
| `CriptoInfo` | cryptocurrency | 755 | 73 |
| `DeportesCuatro` | sports | 872 | 90 |
| `Nutricion` | nutrition | 297 | 37 |
| `SensaCine` | film | 778 | 82 |
| `Visita_Madrid` | Madrid tourism | 757 | 68 |
| **Total** | | **3,459** | **350** |

Counts are before cleaning; duplicates and tweets left empty after cleaning are removed in the analysis, as is any test tweet that also appears in the training set. This leaves 2,602 training and 241 test tweets. Film loses the most: many of its tweets repeat the same template, so only 16 film test tweets remain.

## Fashion-MNIST

Public dataset ([Zalando Research](https://github.com/zalandoresearch/fashion-mnist)), downloaded automatically by `keras3::dataset_fashion_mnist()`: 60,000 training and 10,000 test images, 28 × 28 grayscale, 10 classes.
