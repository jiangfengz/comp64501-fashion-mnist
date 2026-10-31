# Pipeline report: stage2_recipe_edge

Generated 2026-10-31T03:30:39+00:00.

- stage `edge`: 16/16 runs completed
  - `cnn16-32-64_std_lr2e-02_wd5e-04__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_49296_1377352498_334>, error code: <1455>; failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_51688_1927578909_930>, error code: <1455>)
  - `cnn16-32-64_std_lr2e-02_wd5e-04__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_53188_3696433365_354>, error code: <1455>; failed: exit code 1: Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `cnn16-32-64_std_lr2e-02_wd5e-03__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_41740_316142770_352>, error code: <1455>; failed: exit code 1: Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `cnn16-32-64_std_lr2e-02_wd5e-03__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: bad allocation; failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_50436_829169274_994>, error code: <1455>)
  - `cnn16-32-64_std_lr2e-02_wd5e-02__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: RuntimeError: bad allocation)
  - `cnn16-32-64_std_lr2e-02_wd5e-02__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 8.00 GiB of which 6.88 GiB is free. Of the allocated memory 691.00 KiB is allocated by PyTorch, and 1.33 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf); failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_50904_1768026070_2284>, error code: <1455>)
  - `cnn16-32-64_std_lr5e-02_wd5e-04__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `cnn16-32-64_std_lr5e-02_wd5e-04__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorAlreadyMapped' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `cnn16-32-64_std_lr5e-02_wd5e-03__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: RuntimeError: FIND was unable to find an engine to execute this computation)
  - `cnn16-32-64_std_lr5e-02_wd5e-03__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `cnn16-32-64_std_lr5e-02_wd5e-02__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.; failed: exit code 1: RuntimeError: bad allocation)
  - `cnn16-32-64_std_lr5e-02_wd5e-02__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: bad allocation; failed: exit code 1: Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `mlp120_std_lr1e-03_wd5e-03__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_42652_2530211118_1210>, error code: <1455>; failed: exit code 1: Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `mlp120_std_lr1e-03_wd5e-03__holdout__s1` completed on attempt 3 (earlier: failed: exit code 1: MemoryError; failed: exit code 1: Search for `cudaErrorUnknown' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.)
  - `mlp120_std_lr3e-03_wd5e-03__holdout__s0` completed on attempt 3 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_47780_3177303412_1000>, error code: <1455>; failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_60752_2103929532_0>, error code: <1455>)
  - `mlp120_std_lr3e-03_wd5e-03__holdout__s1` completed on attempt 2 (earlier: failed: exit code 1: RuntimeError: Couldn't open shared file mapping: <torch_54140_1226360795_2422>, error code: <1455>)
- stage `cv`: 10/10 runs completed

**Total: 26/26 planned runs completed.**

## Results

| run_id | params | final_val_acc | best_val_acc | best_epoch | n_epochs | train_time_s |
|---|---|---|---|---|---|---|
| cnn16-32-64_std_lr2e-02_wd5e-02__holdout__s0 | 24058 | 0.9247 | 0.9247 | 30 | 30 | 174.3000 |
| cnn16-32-64_std_lr2e-02_wd5e-02__holdout__s1 | 24058 | 0.9260 | 0.9260 | 30 | 30 | 165.6000 |
| cnn16-32-64_std_lr2e-02_wd5e-03__holdout__s0 | 24058 | 0.9253 | 0.9259 | 29 | 30 | 170.1000 |
| cnn16-32-64_std_lr2e-02_wd5e-03__holdout__s1 | 24058 | 0.9237 | 0.9237 | 30 | 30 | 174.6000 |
| cnn16-32-64_std_lr2e-02_wd5e-04__holdout__s0 | 24058 | 0.9246 | 0.9256 | 29 | 30 | 173.7000 |
| cnn16-32-64_std_lr2e-02_wd5e-04__holdout__s1 | 24058 | 0.9263 | 0.9263 | 30 | 30 | 171.4000 |
| cnn16-32-64_std_lr5e-02_wd5e-02__holdout__s0 | 24058 | 0.9236 | 0.9240 | 29 | 30 | 171.0000 |
| cnn16-32-64_std_lr5e-02_wd5e-02__holdout__s1 | 24058 | 0.9237 | 0.9249 | 29 | 30 | 188.3000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__cv0__s0 | 24058 | 0.9187 | 0.9187 | 30 | 30 | 131.0000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__cv1__s0 | 24058 | 0.9270 | 0.9270 | 30 | 30 | 131.3000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__cv2__s0 | 24058 | 0.9208 | 0.9212 | 28 | 30 | 131.3000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__cv3__s0 | 24058 | 0.9214 | 0.9214 | 28 | 30 | 133.5000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__cv4__s0 | 24058 | 0.9246 | 0.9246 | 30 | 30 | 132.7000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__holdout__s0 | 24058 | 0.9250 | 0.9265 | 29 | 30 | 184.6000 |
| cnn16-32-64_std_lr5e-02_wd5e-03__holdout__s1 | 24058 | 0.9280 | 0.9280 | 28 | 30 | 188.4000 |
| cnn16-32-64_std_lr5e-02_wd5e-04__holdout__s0 | 24058 | 0.9262 | 0.9262 | 30 | 30 | 165.1000 |
| cnn16-32-64_std_lr5e-02_wd5e-04__holdout__s1 | 24058 | 0.9261 | 0.9273 | 27 | 30 | 166.3000 |
| mlp120_std_lr1e-03_wd5e-03__holdout__s0 | 95410 | 0.8807 | 0.8817 | 26 | 30 | 161.5000 |
| mlp120_std_lr1e-03_wd5e-03__holdout__s1 | 95410 | 0.8804 | 0.8805 | 28 | 30 | 162.3000 |
| mlp120_std_lr3e-03_wd5e-03__cv0__s0 | 95410 | 0.8744 | 0.8748 | 29 | 30 | 127.2000 |
| mlp120_std_lr3e-03_wd5e-03__cv1__s0 | 95410 | 0.8833 | 0.8833 | 30 | 30 | 117.3000 |
| mlp120_std_lr3e-03_wd5e-03__cv2__s0 | 95410 | 0.8824 | 0.8824 | 30 | 30 | 118.2000 |
| mlp120_std_lr3e-03_wd5e-03__cv3__s0 | 95410 | 0.8807 | 0.8807 | 30 | 30 | 118.0000 |
| mlp120_std_lr3e-03_wd5e-03__cv4__s0 | 95410 | 0.8855 | 0.8858 | 29 | 30 | 108.2000 |
| mlp120_std_lr3e-03_wd5e-03__holdout__s0 | 95410 | 0.8859 | 0.8859 | 30 | 30 | 110.3000 |
| mlp120_std_lr3e-03_wd5e-03__holdout__s1 | 95410 | 0.8812 | 0.8815 | 27 | 30 | 159.9000 |
