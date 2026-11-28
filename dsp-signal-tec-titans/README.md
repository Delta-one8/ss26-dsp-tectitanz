# DSP Track: Recovering Message Signals from Noisy Mixtures

Team **Tech Titanz** - Silicon Sprint, DSP Track.

Recovers a clean message from a mixture corrupted by a drifting tone, hopping
tones and a step-changing broadband noise floor.

- **Phase 1 (blind):** STFT -> persistent-tone detection -> adaptive notch -> Wiener gain -> inverse STFT
- **Phase 2 (reference-aided):** NLMS cancellation using the reference -> Phase 1 clean-up on the residual

## Requirements

Python 3.12+ and the packages in `requirements.txt` (`numpy`, `scipy`).

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Phase 1 (blind)
python solution.py mixture.wav recovered.wav

# Phase 2 (with reference)
python solution.py mixture.wav recovered.wav reference.wav

# Synthetic self-test (no files needed)
python solution.py
```

From Python:

```python
from solution import recover_blind, recover_with_reference
y1 = recover_blind(mixture)                      # 1-D float32, 80000 samples
y2 = recover_with_reference(mixture, reference)
```

Output is always a 1-D finite `float32` array of exactly 80000 samples within [-1, 1].

## AI disclosure

This code was written with the assistance of an AI tool (Anthropic Claude).
See `technical_report.pdf` in the submission for details.
