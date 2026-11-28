# Stuck log: every problem we hit, and how it was fixed

Raw notes kept during the work. The "where I got stuck" note in the submission is
written separately, in my own words.

## 1. Python 3.14 is newer than what MobileCLIP lists (27 Nov, setup)
- **Problem:** Apple's README sets up Python 3.10, and its `setup.py` lists 3.7 to 3.10.
  My laptop only has Python 3.14.6.
- **Check:** asked PyTorch's package index which builds exist for 3.14 before installing.
  torch 2.14.1 with CUDA 13.0 exists, and Apple's `setup.py` only requires Python >= 3.7.
- **Outcome:** installed on 3.14 and the setup check passed. No downgrade needed.
  Risk kept in mind: Apple did not test on 3.14.

## 2. `pip index` returned exit code 255 (27 Nov, setup)
- **Problem:** the version check command reported an error code.
- **Cause:** pip prints a warning that `pip index` is experimental; PowerShell treated the
  warning text as an error. The version list itself was correct.
- **Fix:** none needed; read the output instead of trusting the exit code.

## 3. PyTorch install took more than 10 minutes (27 Nov, setup)
- **Problem:** the install did not finish within the 10-minute limit of the tool running it.
- **Cause:** the CUDA build of PyTorch is about 3 GB.
- **Fix:** let it finish in the background, then checked `torch.cuda.is_available()` was True.

## 4. SyntaxWarning: "\S" is an invalid escape sequence (27 Nov, setup)
- **Problem:** `scripts/check_setup.py` printed a warning at the top of its output.
- **Cause:** the docstring contained the Windows path `.venv\Scripts`; Python reads `\S`
  as an escape sequence.
- **Fix:** made the docstring a raw string (`r"""..."""`).

## 5. Git refused to add `results/setup_check.log` (27 Nov, setup)
- **Problem:** `git add` failed with "The following paths are ignored".
- **Cause:** the Python `.gitignore` template ignores every `*.log` file.
- **Fix:** added `!results/*.log` and `!results/**/*.log` to `.gitignore`, so logs in
  `results/` (the raw evidence) are tracked. Committed separately.

## 6. The committed setup log had only 3 lines (27 Nov, setup)
- **Problem:** `results/setup_check.log` was cut short after the first commit.
- **Cause:** the command piped the output through `Tee-Object` (write to file) and then
  `Select-Object -First 3` (show 3 lines on screen). In PowerShell, `-First 3` stops the
  whole pipeline after 3 lines, so the file stopped too.
- **Fix:** reran with `Out-File` and no preview, got all 19 lines, committed as a separate
  fix rather than rewriting history.
- **Lesson:** never put `Select-Object -First` after a command that writes the log file.

## 7. Moving the project folder: will the virtual environment still work? (28 Nov, move)
- **Problem:** I moved the project from `D:\Users\Ashmit.Sharma\SOP-TrackF` to
  `D:\SOP proj\SOP-TrackF`. A virtual environment remembers the folder it was created in,
  and the `.exe` shortcuts in `.venv\Scripts` (such as `pip.exe`) contain the old path.
- **What I did:** copied instead of moving, then tested the copy before deleting anything.
  Running `.venv\Scripts\python.exe` directly (and `python.exe -m pip` instead of `pip.exe`)
  works from the new folder: the setup check passed with CUDA and the same 53.8 M parameters.
- **Rule from now on:** always call `.\.venv\Scripts\python.exe` (or `-m pip`), never `pip.exe`.

## 8. The copy command was reported as "failed" with exit code 1 (28 Nov, move)
- **Problem:** the tool running `robocopy` marked it failed because the exit code was not 0.
- **Cause:** robocopy uses its own exit codes: 1 means "files copied successfully", and only
  8 or higher means real errors. Its summary showed 3.919 GB copied, 0 failed.
- **Fix:** none needed. Confirmed by comparing file counts and byte totals of both folders.

## 9. The old folder could not be fully deleted (28 Nov, move)
- **Problem:** after deleting every file, Windows refused to remove the empty folder
  `D:\Users\Ashmit.Sharma\SOP-TrackF` ("being used by another process").
- **Cause:** the terminal session was still working inside that folder.
- **Fix:** left the empty folder; it can be deleted in File Explorer once nothing is using it.

## 10. Data check log full of progress bars and "RemoteException" lines (28 Nov, step 2)
- **Problem:** the first `results/data_check.log` contained download progress bars and many
  lines reading `System.Management.Automation.RemoteException`.
- **Cause:** Hugging Face prints progress bars on the error stream. PowerShell wraps each
  blank line from that stream as a `RemoteException` object, which then gets written as text.
- **Fix:** set `HF_HUB_DISABLE_PROGRESS_BARS=1` and filtered out those wrapper lines. The data
  was already downloaded, so the rerun only re-checked it. The result (1000 images,
  5000 captions) was the same both times.

## 11. GPU and CPU gave slightly different embeddings for the same model (28 Nov, step 3)
- **Problem:** in the first baseline run, the same FP32 model gave embeddings that differed by
  up to 1.9e-3 between the GPU and the CPU. Rounding noise in FP32 should be around 1e-6.
- **Hypothesis:** TF32. On recent NVIDIA GPUs PyTorch runs convolutions in TF32 by default
  (`torch.backends.cudnn.allow_tf32 = True`), which keeps fewer digits than FP32.
- **Test:** embedded 64 images and 64 captions on the CPU, then on the GPU with TF32 on and off
  (`results/baseline/tf32_check.log`). With TF32 on, the image embeddings differed by 6.05e-04;
  with TF32 off, by 1.35e-06. Hypothesis confirmed.
- **Fix:** added `GPU_ALLOW_TF32 = False` to `scripts/config.py`, so the FP32 baseline really
  is FP32 on both devices, and reran. Recall did not change (I->T R@1 85.7 both times), but GPU
  latency roughly doubled (image encoder 7.8 ms -> 17.4 ms). The first run is kept in
  `results/baseline_tf32_default/`.

## 12. Weights size written as "205.93 MB" (28 Nov, step 3)
- **Problem:** the baseline reported 215.9 MB for the checkpoint, but `COMMANDS.md` said 205.93 MB.
- **Cause:** the step 1 command divided by 1024 x 1024, which gives MiB, not MB.
  215,9xx,xxx bytes = 215.9 MB = 205.93 MiB. Same file, different unit.
- **Fix:** corrected `COMMANDS.md`. All scripts use decimal MB (1 MB = 1,000,000 bytes).
