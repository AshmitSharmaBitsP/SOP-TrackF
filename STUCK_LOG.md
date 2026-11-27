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
