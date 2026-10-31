# Fashion-MNIST training data exploration

Only the 60,000 training images were loaded; no official test data were used.
Images: 28 × 28 pixels; raw dtype: uint8.
Class counts: T-shirt/top: 6,000; Trouser: 6,000; Pullover: 6,000; Dress: 6,000; Coat: 6,000; Sandal: 6,000; Shirt: 6,000; Sneaker: 6,000; Bag: 6,000; Ankle boot: 6,000.
Largest minus smallest class count: 0.

## Pixel statistics and normalisation

Full training mean/std on [0, 1]: **0.2860 / 0.3530** (population std).
Zero pixels: 50.21% of all training pixels.
Training-part statistics from the existing fixed splits:
- holdout: mean 0.2860, std 0.3530; absolute differences 0.00004036 / 0.00006435.
- cv_fold0: mean 0.2865, std 0.3532; absolute differences 0.00046733 / 0.00021716.
- cv_fold1: mean 0.2861, std 0.3529; absolute differences 0.00004612 / 0.00009297.
- cv_fold2: mean 0.2859, std 0.3529; absolute differences 0.00010327 / 0.00011229.
- cv_fold3: mean 0.2857, std 0.3529; absolute differences 0.00032482 / 0.00009166.
- cv_fold4: mean 0.2860, std 0.3531; absolute differences 0.00008536 / 0.00007916.
Maximum absolute mean/std differences vs full: 0.00046733 / 0.00021716.
These equal 0.001324 normalised units of mean shift and 0.0615% of the full std, so using the full-training-set constants in Normalize for every split leaks no meaningful validation information.

## Exact duplicates

MD5 duplicate groups: 0; images in those groups: 0; groups with conflicting labels: 0.

## Hold-out proxy classifiers

Both proxies fit 50,000 images and validate on 10,000 images from the saved split.
Nearest class mean on raw pixels: **69.03%** accuracy.
PCA-50 + 5-NN: **86.18%** accuracy; PCA is fitted on hold-out training images only.
Per-class PCA + 5-NN recall: T-shirt/top: 86.70%; Trouser: 96.90%; Pullover: 76.30%; Dress: 89.40%; Coat: 76.80%; Sandal: 87.50%; Shirt: 62.00%; Sneaker: 93.60%; Bag: 96.80%; Ankle boot: 95.80%.
Largest directional confusion counts: Shirt → T-shirt/top: 170; Pullover → Coat: 132; Coat → Pullover: 118; Shirt → Pullover: 103; T-shirt/top → Shirt: 84.
Most correlated distinct class means: Coat / Shirt: 0.9669; Pullover / Coat: 0.9576; Pullover / Shirt: 0.9479; Trouser / Dress: 0.8785; Sandal / Sneaker: 0.8733.
The proxies measure pixel-space similarity; these validation scores are not final-model test results.

## Figures

- [Ten random training examples per class](samples_grid.png)
- [Per-class mean and pixel-standard-deviation images](class_mean_images.png)
- [Class-mean Pearson correlation heatmap](class_similarity.png)
- [All-pixel histogram on a log count scale](pixel_histogram.png)
- [Row-normalised hold-out PCA + 5-NN confusion](proxy_confusion.png)
