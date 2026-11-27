# Use of AI tools

The task allows AI tools for coding help, provided their use is stated. This file lists
everything an AI tool did in this repository, updated as the work goes on.

**Tool:** Claude (Anthropic, model Claude Opus 5.5) inside the Claude Code desktop app.
Every commit Claude helped write ends with a `Co-Authored-By: Claude` line, so the
history shows it.

**How I worked with it:** I chose the paper (MobileCLIP, CVPR 2024) and the smallest
variant (S0), and set the rules (seed 43, small commits, raw evidence, honesty about gaps).
Claude explained each step before running it, and I approved each step before it started.

## Step 1: Setup (27 Nov 2026)
- **Commands:** wrote and ran the hardware inspection commands (`nvidia-smi`, Python and OS checks).
- **Install route:** suggested Apple's official `mobileclip` package pinned to one commit,
  and checked that PyTorch supports Python 3.14 with CUDA before installing.
- **Code:** wrote `scripts/check_setup.py`.
- **Repository files:** edited `.gitignore`, generated `requirements.txt` from `pip freeze`,
  and wrote `COMMANDS.md` and this file.
- **Debugging:** found and fixed the problems recorded in `STUCK_LOG.md` (entries 1 to 6),
  two of which were its own mistakes (entries 4 and 6).
- **Commits:** wrote the commit messages.
- **Explanations:** explained CUDA builds, virtual environments, why weights stay out of Git,
  and the parameter count.

## Not written by AI
- The final two-page report, the note on where I got stuck, and the week-two paragraph
  are written by me, in my own words.
