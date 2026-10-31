# Stage 1 speed benchmark

Model {'arch': 'simple_cnn', 'channels': [32, 64, 128]}, 3 epochs on the 50,000-image hold-out training set, RTX 4070 Laptop GPU. steady_epoch_s = fastest of epochs 2-3 (training + validation).

## Settings (one run at a time)

| run_id | workers | amp | batch | first_epoch_s | steady_epoch_s | process_s | startup_overhead_s | final_val_acc | train_images_per_s |
|---|---|---|---|---|---|---|---|---|---|
| bench-w0__holdout__s0 | 0 | True | 128 | 20.2010 | 15.8830 | 63.0000 | 8.2000 | 0.8880 | 3147.9260 |
| bench-w2__holdout__s0 | 2 | True | 128 | 17.1120 | 6.7400 | 39.0000 | 5.8000 | 0.8880 | 7418.8810 |
| bench-w4__holdout__s0 | 4 | True | 128 | 18.4080 | 3.4690 | 36.0000 | 8.1000 | 0.8900 | 14411.8850 |
| bench-w8__holdout__s0 | 8 | True | 128 | 27.5450 | 2.2790 | 42.0000 | 6.9000 | 0.8900 | 21940.8120 |
| bench-w4-noamp__holdout__s0 | 4 | False | 128 | 14.4800 | 3.5970 | 33.0000 | 8.5000 | 0.8890 | 13899.5020 |
| bench-w4-b256__holdout__s0 | 4 | True | 256 | 18.3410 | 3.3760 | 36.0000 | 8.1000 | 0.8800 | 14809.7900 |
| bench-w4-trivial__holdout__s0 | 4 | True | 128 | 20.9580 | 6.0930 | 42.0000 | 6.1000 | 0.8680 | 8206.7820 |
| bench-w8-trivial__holdout__s0 | 8 | True | 128 | 27.4980 | 3.1770 | 45.0000 | 8.3000 | 0.8670 | 15739.3960 |

## Runs sharing the GPU

| parallel | runs | wall_s | mean_steady_epoch_s | epochs_per_minute_total |
|---|---|---|---|---|
| 1 | 2 | 73.0000 | 3.4400 | 4.9300 |
| 2 | 4 | 78.0000 | 3.8900 | 9.2300 |
| 4 | 4 | 51.0000 | 5.5700 | 14.1200 |
