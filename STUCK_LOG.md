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

## 13. INT8 quantization dropped accuracy by 11 points (28 Nov, step 4)
- **Problem:** after dynamic INT8 quantization of all Linear layers, image-to-text R@1 fell
  from 85.7 to 74.7. INT8 dynamic quantization of CLIP-like models usually costs much less.
- **What I did:** kept the result as it is, and wrote `scripts/diagnose_quant.py` to quantize
  parts of the model separately (`results/quant_int8_dynamic/diagnosis.log`).
- **Finding:** text encoder only: 74.4. Image encoder only: 85.8 (no loss). Each of the four
  image-encoder Linear layers alone: 85.4 to 85.6. All layers with per-channel weight scales:
  75.3 (barely better). So the whole drop comes from the text encoder, and better weight
  scales do not fix it.
- **Interpretation (not yet proven):** the problem is most likely the activations. Dynamic
  quantization converts each layer's input to INT8 with one scale for the whole tensor; a few
  very large values (outliers) would squash all the other values into a few integer levels.
  Checking this needs the activation ranges inside the text encoder: a week-2 task.
- **Not done:** quantizing the 16 text-encoder Linear layers one at a time, to find whether one
  layer causes most of the drop. Skipped for time.

## 14. The diagnostic "failed" with exit code 120 (28 Nov, step 4)
- **Problem:** `diagnose_quant.py` printed every result, then exited with code 120 and
  "Exception ignored while flushing sys.stdout".
- **Cause:** my clean-up code closed the log file while `sys.stdout` still pointed at it, so
  Python's last flush at exit failed. All results were already saved.
- **Fix:** restore the normal console streams before closing the file. Not rerun (10 minutes,
  and the results do not depend on the clean-up code).

## 15. The INT8 run's temporary log was committed empty (28 Nov, step 4)
- **Problem:** `results/quant_int8_dynamic/diagnosis_tmp/run.log` was committed (and pushed)
  as an empty file.
- **Cause:** the commit was made while the diagnostic was still running, before it had
  written anything to its temporary log.
- **Fix:** removed it in a later commit; the finished log is `diagnosis.log`.
- **Lesson:** wait for a running job to finish before committing its folder.

## 16. PyTorch says its quantization API is deprecated (28 Nov, step 4)
- **Problem:** `quantize_dynamic` prints a DeprecationWarning saying `torch.ao.quantization`
  "will be removed in 2.10" and should be replaced by the `torchao` library.
- **What I found:** we use torch 2.14.1 and it still works, so the "2.10" date in the warning is
  already out of date. The warning is saved in `results/quant_int8_dynamic/run.log`.
- **Consequence:** this method may not exist in future PyTorch versions; `requirements.txt` pins
  the versions that work. Moving to `torchao` is a possible week-2 task.

## 17. A quick rerun would have overwritten the full results (28 Nov, step 7)
- **Problem:** setting `NUM_IMAGES = 200` for a fast live rerun would have written into
  `results/baseline/` and `results/quant_int8_dynamic/`, replacing the committed full results.
- **Fix:** runs on a subset now go to folders ending in `_n<NUM_IMAGES>` (`common.run_suffix()`),
  and `compare.py` reads the matching folders. Tested: after a 200-image run, `git status`
  showed only new folders.

## 18. Rehearsal: recall went UP and latency doubled on 200 images (28 Nov, step 7)
- **Recall higher (R@1 95.5 vs 85.7):** expected. With 200 images there are only 1,000 captions
  to choose from instead of 5,000, so retrieval is easier. Subset recall is not comparable with
  the paper; the scripts label it so.
- **Latency doubled (CPU image encoder 108 ms vs 48 ms):** the number of images does not affect
  the time to encode one image, so this is the laptop's state (temperature, power mode or
  background programs). More evidence that laptop timings must be read with caution.

## 19. Editing config.py from PowerShell added an invisible BOM (28 Nov, step 7)
- **Problem:** for the rehearsal, `NUM_IMAGES` was changed with PowerShell's `Set-Content
  -Encoding utf8`, which writes a byte-order mark (BOM) at the start of the file.
- **Fix:** removed the BOM when setting the value back to `None`; `git diff` showed no changes.
  For the live rerun, edit `config.py` in an editor instead.

## 20. FP16 dynamic quantization is not supported on this laptop (28 Nov, step 7)
- **Problem:** before offering `QUANT_DTYPE = "float16"` as a live-rerun option, I tested it
  (200 images). `quantize.py` crashed: `RuntimeError: quantized::linear_prepack_fp16 is
  currently not supported by ONEDNN` (`results/quant_float16_dynamic_n200/run.log`).
- **Cause:** PyTorch picks a quantization engine per CPU; on this machine the only one is
  `onednn`, which has no FP16 version of the dynamic Linear layer.
- **Fix:** removed FP16 from the README's live-rerun options and documented it in `config.py`.
  INT8 is the only bit width this method supports here.
- **Lesson:** test every option before telling someone they can use it live.
