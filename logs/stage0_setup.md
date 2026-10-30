# Stage 0: environment setup log

Date: 2026-10-30, Windows 11, RTX 4070 Laptop GPU.
Status: ALL STEPS DONE. The Docker checks passed after the student updated Docker Desktop to 4.97.0
(see the last section, "Docker checks after Docker Desktop update"; the sections in between record the earlier attempts).

## 1. Tool versions

```
git version 2.56.0.windows.1
uv 0.9.24  ->  upgraded to uv 0.13.6 (329bf9448 2026-10-26 x86_64-pc-windows-msvc)   [D:\anaconda3\Scripts\uv.exe]
Docker version 29.6.1, build 8900f1d   (Docker Desktop 4.81.0)
NVIDIA-SMI 617.42   KMD Version: 617.42   CUDA UMD Version: 13.4
GPU 0: NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB
```

`docker info`: daemon NOT running at first (`failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`).
Docker Desktop was started but its backend crashed on startup (see Problems).

## 2. Clone

- Repo: https://github.com/sara-es/COMP64501-Topics-in-Machine-Learning-Coursework.git, cloned into `code assignment\`
- Upstream commit: `78fe022a5e3aa6cea56a4b30afc8120569b24e84` (2026-10-28 "Update README.md")
- Local branch: `work`

## 3. STUDENT_ID, uv sync, notebook

- `submission/STUDENT_ID.py`: `STUDENT_ID = '14431384'`
- `uv sync`: CPython 3.12.12, `.venv` created, 54 packages, ~25 s (first run, with uv 0.9.24)
- `uv add --dev notebook`: `notebook>=7.6.4` added to the dev group (done again with uv 0.13.6, see Problems)

## 4. CUDA wheels for Windows

Index chosen: **cu126**, not cu128. The cu128 index only goes up to torch 2.11.0 / torchvision 0.26.0
for win_amd64 cp312, while the lock (and so Docker) uses torch 2.14.1 / torchvision 0.29.1.
cu126 has exactly `torch-2.14.1+cu126` and `torchvision-0.29.1+cu126` for win_amd64, so Windows and Docker
run the same torch version. (cu130 also has 2.14.1; the driver supports CUDA 13.4.)

`uv lock`:
```
Resolved 122 packages in 536ms
Updated torch v2.14.1, v2.14.1+cpu -> v2.14.1, v2.14.1+cpu, v2.14.1+cu126
Updated torchvision v0.29.1, v0.29.1+cpu -> v0.29.1, v0.29.1+cpu, v0.29.1+cu126
```
`uv sync`: downloaded torch (2.4 GiB) + torchvision, ~112 s.

GPU check:
```
> uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
2.14.1+cu126 True NVIDIA GeForce RTX 4070 Laptop GPU
```

uv.lock Linux entries stayed CPU: **yes**.
- `torch 2.14.1+cpu` and `torchvision 0.29.1+cpu` still come from `https://download.pytorch.org/whl/cpu`,
  marker `sys_platform == 'linux'`; their source, wheel lists (12 and 8 wheels) and dependencies are
  identical to the upstream lock.
- `+cu126` entries are only for `sys_platform == 'win32'`; no `nvidia-*` packages were added.
- Lock stays at `revision = 5`.

## 5. Training + model_calls.py with the example model

Unmodified example model (MLP 784-128-10, 101,770 params, 1 epoch, CPU since `main()` uses `USE_GPU=False`).
Full stdout: `logs/stage0_training_stdout.txt` (mostly dataset download progress).

```
> uv run -m submission.fashion_training
Loading Fashion-MNIST dataset...
Using device: cpu
Epoch [1/1], Training Loss: 0.5262
Epoch [1/1], Val Loss: 0.4213, Accuracy: 0.8487
```
23 s in total, including the first Fashion-MNIST download into `data/`. `submission/model_weights.pth` = 409,561 bytes.

Full stdout of `model_calls.py` (also in `logs/stage0_model_calls_stdout.txt`), 7.7 s:
```
> uv run model_calls.py
Using device: cpu
Epoch [1/1], Training Loss: 2.3145
Epoch [1/1], Val Loss: 2.6013, Accuracy: 0.0000
STUDENT_ID: 14431384
ACCURACY_CHECK: FAILED
PARAMETERS: 101770
TRAINING_CHECK: PASSED
```
As expected for the example model: one epoch reaches 0.8424 on the public test set (< 0.88), and it has 101,770 params (> 100,000).
The "Epoch ... Accuracy: 0.0000" lines come from `utils.training_check`, which trains on 30 random dummy images.

## 6. Submission zip + Docker test

```
> uv run create_submission.py
...
Added (optional): .dockerignore
Added (optional): submission/engine.py
Creating 14431384.zip...
Submission package created successfully.
File: 14431384.zip
Size: 0.48 MB
Files included: 12
```
`14431384.zip` = 501,967 bytes (0.48 MB; the limit is 2 MB). Full stdout: `logs/stage0_create_submission_stdout.txt`.
Unzipped into `docker_test\14431384\` (12 files: the weights are 409,561 bytes, uv.lock 358,367).

Docker build / `run --network=none` / `run` / torch check inside the container: NOT RUN YET.
Docker Desktop cannot start until the laptop is restarted (Problem 3).

## 7. Commit

`bbf0c5d Stage 0: environment setup, STUDENT_ID, CUDA index for Windows` on branch `work` (local only, not pushed).
Files: `.gitignore` (+`docker_test/`, `*.zip`; `data/` was already there), `pyproject.toml`, `uv.lock`,
`submission/STUDENT_ID.py`.

## Timings

- One epoch of the example MLP (48k train + 12k val, batch 32, seed 0), timed separately, weights not saved:
  `USE_GPU=False: 6.1s`, `USE_GPU=True: 4.4s`. Such a small model is limited by the per-sample PIL->tensor
  data loading, so the GPU gain is small here; expect a larger gap with a CNN.
- `uv sync` with the CUDA wheels: ~112 s (2.4 GiB torch download); `model_calls.py`: 7.7 s.

## Problems and fixes

1. **uv version mismatch (fixed).** The local uv was 0.9.24 (pip-installed in Anaconda base), but the
   Dockerfile pins `uv==0.13.6` and the upstream lock is `revision = 5`. uv 0.9.24 rewrote the lock
   down to `revision = 3` (about 1000 changed lines), which risks `uv sync --locked` failing in Docker.
   Fix: reverted pyproject.toml/uv.lock, ran `D:\anaconda3\python.exe -m pip install "uv==0.13.6"`
   (rollback: `pip install uv==0.9.24`), then redid `uv sync` + `uv add --dev notebook`. The lock now
   stays at revision 5, with only additive changes.
   (The official installer was not used: it installs into `%USERPROFILE%\.local\bin`, which is on the
   user PATH, and Anaconda's `Scripts` is on the machine PATH, which comes first, so the old uv would
   still have been picked.)
2. **Running the repo's scripts on the host was blocked** by Claude Code's auto-mode permission check
   ("Code from External"). Fixed: the student approved it ("两个都可以"), and steps 5-6 then ran.
3. **Docker Desktop 4.81.0 crashes on startup**:
   `initializing Inference manager: listening on unix://C:/Users/江枫/AppData/Local/Docker/run/dockerInference:
   remove ...: The file cannot be accessed by the system.`
   Cause: stale 0-byte socket files (reparse points) from 2026-10-09 in `%LOCALAPPDATA%\Docker\run\`
   (`dockerInference`, `dockerEthernetVfkit`, `userAnalyticsOtlpHttp.sock`); `fsutil` gives "Error 1920".
   The WSL distro `docker-desktop` is Stopped.
   Tried, with the student's OK: quit Docker Desktop (all docker processes stopped), then `Remove-Item -Force`,
   `cmd /c del /f /q` and `fsutil reparsepoint delete` on the three files. All failed with
   "The file cannot be accessed by the system" (Error 1920), so the files are still there.
   Not fixed yet: **restart the laptop**, then delete the three files (or check they are gone) and start
   Docker Desktop. Docker Desktop is currently quit.
   Do NOT press "Reset to factory defaults" (wipes images and settings).
4. Git warns "LF will be replaced by CRLF" for pyproject.toml/uv.lock (uv writes LF, `core.autocrlf=true`).
   Harmless: the repo stores LF.

## To finish after the laptop restart

```powershell
# 1. Clear the stale sockets (should now succeed), then start Docker Desktop and wait for "Engine running"
Remove-Item -Force "$env:LOCALAPPDATA\Docker\run\dockerInference","$env:LOCALAPPDATA\Docker\run\dockerEthernetVfkit","$env:LOCALAPPDATA\Docker\run\userAnalyticsOtlpHttp.sock"
& "C:\Program Files\Docker\Docker\Docker Desktop.exe"
docker info

# 2. Step 6 Docker checks
cd "E:\UK\上学期\Machine Learning\code assignment\docker_test\14431384"
docker build -t test .
docker run --rm --network=none test
docker run --rm test
docker run --rm test uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 2.14.1+cpu False
```

## Docker checks after the restart (2026-10-30, attempt 2): Docker Desktop still cannot start

- Laptop rebooted (LastBootUpTime 21:37:14). The three stale files in `%LOCALAPPDATA%\Docker\run` were still
  undeletable: `Remove-Item -Force` gives "系统无法访问此文件" (Error 1920), so a reboot does not clear them.
- Tried (reversible, nothing deleted): renamed `%LOCALAPPDATA%\Docker\run` to `run.stale-20261009` and started
  Docker Desktop. It got past the Inference manager, created a NEW `run\dockerInference` socket, then crashed
  on the next stale socket:
  ```
  backend crashed ... starting services: initializing Secrets Engine: listening on
  unix://C:/Users/江枫/AppData/Local/docker-secrets-engine/engine.sock: remove
  C:/Users/江枫/AppData/Local/docker-secrets-engine/engine.sock: The file cannot be accessed by the system.
  (listener: The filename, directory name, or volume label syntax is incorrect.)
  ```
  (`docker-secrets-engine\engine.sock` is another 0-byte socket from 2026-10-09 10:14:46.)
- Key finding: the NEW socket Docker had just created is ALSO inaccessible (`fsutil reparsepoint query` ->
  Error 1920) and cannot be deleted. So this is not just old junk: on this Windows build
  (Windows 10 Home China 26H2, build 26300.9818, an Insider build; C: is NTFS) Windows file APIs cannot open
  or delete AF_UNIX socket files at all, and every Docker crash leaves another undeletable socket behind.
- Undone: Docker quit, the new folder was renamed to `run.new-20261030` (it holds the one undeletable new socket),
  and `run.stale-20261009` was renamed back to `run`. The Docker state is as before, plus that one extra folder.
- `docker build` / `docker run --network=none` / `docker run` / the torch check in the container: NOT RUN.

Closest check possible without Docker, on the unzipped submission (`docker_test\14431384`), with the Dockerfile's uv version:
```
> uv --version
uv 0.13.6 (329bf9448 2026-10-26 x86_64-pc-windows-msvc)
> uv lock --check          # the same lock-freshness check that `uv sync --locked` does in the Dockerfile
Resolved 122 packages in 1ms
exit=0
> uv export --frozen --no-dev --no-hashes   (torch lines)
torch==2.14.1+cpu ; sys_platform == 'linux'
torch==2.14.1+cu126 ; sys_platform == 'win32'
torchvision==0.29.1+cpu ; sys_platform == 'linux'
torchvision==0.29.1+cu126 ; sys_platform == 'win32'
```
So the submitted lock should pass `uv sync --locked` in `python:3.12-slim` and install the +cpu builds,
but that is not proven until a real `docker build` runs.

## Docker checks after Docker Desktop update (2026-10-30 22:13)

The student updated Docker Desktop: **4.81.0 -> 4.97.0** (`Docker version 29.9.2, build a82e528`). It now starts:
it moved the old undeletable sockets aside by itself (`run\dockerEthernetVfkit.stale`,
`run\userAnalyticsOtlpHttp.sock.stale`) and created fresh ones. The WSL distro `docker-desktop` is Running.
`docker info`: `Server 29.9.2 | Docker Desktop | 32 CPUs`. No settings were changed and nothing was reset.
The leftover `%LOCALAPPDATA%\Docker\run.new-20261030` (one old socket) is left in place.

| Check | Result |
|---|---|
| `docker run --rm hello-world` | PASS: "Hello from Docker! ... appears to be working correctly." |
| `docker build -t test .` | PASS, 52.1 s (first build, including the python:3.12-slim pull) |
| `docker run --rm --network=none test` | PASS (training check), 6.7 s |
| `docker run --rm test` | PIPELINE PASS, 9.3 s; ACCURACY_CHECK FAILED as expected for the 1-epoch example |
| torch in container | PASS: `2.14.1+cpu False` |
| `docker images test` | 1.67 GB on disk, 368 MB content size |

`docker build -t test .` in `docker_test\14431384` (full log: `logs/stage0_docker_build.txt`). Key lines:
```
#7 [3/8] RUN pip install uv==0.13.6
#7 2.887 Successfully installed uv-0.13.6
#9 [5/8] RUN uv sync --locked
#9 0.279 Resolved 122 packages in 0.87ms
#9 0.508 Downloading torch (187.2MiB)
#9 15.05 Installed 22 packages in 188ms
#9 15.05  + torch==2.14.1+cpu
#9 15.05  + torchvision==0.29.1+cpu
#9 DONE 16.8s
#13 naming to docker.io/library/test:latest done
BUILD EXIT=0  ELAPSED=52.1s
```
So the laptop's exact `uv.lock` (sha256 494e341d578f9d32...) passes `uv sync --locked` with uv 0.13.6 and installs the CPU builds.

`docker run --rm --network=none test` (exit 0):
```
Using device: cpu
Epoch [1/1], Training Loss: 2.3544
Epoch [1/1], Val Loss: 2.3762, Accuracy: 0.0000
STUDENT_ID: 14431384
PARAMETERS: 101770
TRAINING_CHECK: PASSED
Well done! Your model passed the training checks.
   To check that inference works, we need to give Docker network access to download the test dataset.
   Please run this again with network access:
       docker run test
```

`docker run --rm test` (exit 0; download progress lines removed, full output in `logs/stage0_docker_run_network.txt`):
```
Using device: cpu
Epoch [1/1], Training Loss: 2.3568
Epoch [1/1], Val Loss: 2.4527, Accuracy: 0.0000
STUDENT_ID: 14431384
ACCURACY_CHECK: FAILED
PARAMETERS: 101770
TRAINING_CHECK: PASSED
```
This matches the local `uv run model_calls.py` result. ACCURACY_CHECK FAILED and 101,770 params are expected for the 1-epoch example model.

Torch inside the container:
```
> docker run --rm test uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
2.14.1+cpu False
```

`docker images test`:
```
IMAGE         ID             DISK USAGE   CONTENT SIZE   EXTRA
test:latest   df33d6df88cb       1.67GB          368MB
```
