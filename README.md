# Gravitational-wave detection with a 1D CNN

A convolutional network that spots binary-black-hole mergers directly in raw LIGO strain —
no template bank, no matched filtering. It reads 2 s of whitened data from both detectors
(Hanford and Livingston) and returns a single number.

Trained on real O1+O2 detector noise with injected waveforms, thresholded at **12 false
alarms per year**, it recovers **7 of the 10** binary-black-hole events in the GWTC-1
catalogue — including GW150914, the first direct detection ever made.

## See it work

```bash
git clone https://github.com/Hugopeb/gw-cnn-detection
cd gw-cnn-detection
pip install -r requirements.txt
PYTHONPATH=src python demo.py
```

The demo downloads 64 s of public strain around GW150914 straight from
[GWOSC](https://gwosc.org), conditions it exactly as the network was trained, slides a 2 s
window across the event and scores every position. Runs on CPU in about two minutes, most
of it spent downloading.

```
peak logit       35.19
threshold z*     6.844
verdict          DETECTED  (5.1x the threshold)
```

![GW150914 detection](results/figures/demo_gw150914.png)

The top panel is the whitened strain: the chirp is visible by eye in both detectors around
t = 0. The bottom panel is the network output as the window slides.

**Why two peaks?** During training the merger was always placed 1.6–1.9 s into the 2 s
window — that is, close to the trailing edge — and time-reversal augmentation was applied
with probability 0.5, mirroring that to the leading edge. So the network learned to expect
the chirp near *an edge*, never in the middle. It fires when the window is positioned to
put the merger there (±0.8 s) and goes firmly negative when the merger sits dead centre.
The consequence is that this model detects well but localises coarsely: the peak position
is not a merger-time estimate.

## The data

| | |
|---|---|
| Source | Real LIGO strain, O1 + O2, from GWOSC — not simulated Gaussian noise |
| Detectors | H1 + L1, both channels fed to the network |
| Window | 2 s at 4096 Hz → input shape `(2, 8192)` |
| Conditioning | Whitened with the segment's own Welch PSD, then bandpassed 30–512 Hz |
| Signals | IMRPhenomD binary-black-hole waveforms, 5–95 M☉, isotropic sky position |
| SNR | Triangular distribution over [4, 20], mode 5 — weighted towards hard cases |
| Held out | The 10 GWTC-1 events are excluded from training and used only for evaluation |

![Anatomy of a training sample](results/figures/sample_anatomy.png)

## The interesting part: why the first version didn't work

The obvious way to build this dataset is two classes: *signal in both detectors* versus
*noise in both*. That version reached a high validation AUC and was still a bad detector,
for a reason that only shows up when you look at what scores highest in pure noise.

The loudest false alarms were **glitches in a single detector**. One scored 92.85 with
`max|H1| = 55.4` and `max|L1| = 1.8` — a violent transient in Hanford, nothing in
Livingston. A real gravitational wave must appear in *both* detectors; a single-detector
transient is exactly what coincidence is supposed to reject. But nothing in that training
set ever taught the network so. With only "loud in both" and "quiet in both" to separate,
the shortcut *loud = signal* fits the training data perfectly and generalises badly. The
network never had to learn coincidence, so it didn't.

The fix was to add the missing class: a **chirp injected into one detector only**, pure
noise in the other, labelled negative. The task stays binary; the composition becomes
50 % signal / 25 % noise / 25 % single-detector glitch. No change to the architecture, the
optimiser, or the training loop.

Result: **`glitch_rejection_rate = 1.00`** — every single-detector glitch in the test set
correctly rejected, and a background tail clean enough to set a usable threshold.

## Results

The threshold is calibrated on the background split so that the false-alarm rate is
12/year (about one per month). That rate is rarer than 50 h of background samples
directly, so the background is extended with **time-slides**: re-pairing `H1[i]` with
`L1[(i+k)]` over 150 non-physical offsets manufactures accidental coincidences and
multiplies the effective background by ~150 (≈0.86 years). The threshold is then read off
the empirical tail instead of extrapolated. This is standard practice in LIGO searches.

| | |
|---|---|
| Validation AUC | 0.9604 |
| Threshold at FAR = 12/yr | z\* = 6.844 (90 % bootstrap CI [6.659, 7.270]) |
| Detection efficiency at z\* | 47.0 % |
| Single-detector glitch rejection | 1.00 |
| GWTC-1 events recovered | **7 / 10** |

An event counts as detected when its peak logit exceeds z\*. Efficiency is measured over
the full injected SNR range [1, 20], which includes signals too weak for any method to
find; the per-bucket breakdown below is the honest way to read it.

![Efficiency vs SNR](results/figures/efficiency_vs_snr.png)

| Injected SNR | [4,6) | [6,8) | [8,10) | [10,15) | [15,20) |
|---|---|---|---|---|---|
| Recall | 0.8 % | 8.5 % | 30.7 % | 71.9 % | 89.2 % |

![GWTC-1 events](results/figures/gwtc1_scatter.png)

## The three it misses, and why

GW151012, GW151226 and GW170818 fall below threshold. The reason is not the spin and not
bad luck — it is **chirp mass**, and it is measurable. Fitting a logistic model to the
5 000 test signals gives

```
log-odds(detection) = 0.494 * SNR + 1.427 * ln(M_chirp)
```

Adding the mass term drops the log-loss from 1801 to 1669, so it carries real information.
The iso-efficiency contours are diagonal: **halving the chirp mass costs roughly 2 units of
SNR.** Lighter systems chirp for longer at lower amplitude, and less of that signal lands
in the 30–512 Hz band the network sees.

Two real events make the trade-off concrete. GW170608 has a *lighter* chirp mass than
GW151226 (8.5 vs 9.7 M☉ in the detector frame) and is detected — because it arrives with
1.9 more units of SNR. The model predicts 5.7 detections out of 10 with a 90 % interval of
3–8; the observed 7 sits comfortably inside it. There is no anomaly to explain.

![Efficiency across SNR and chirp mass](results/figures/efficiency_2d.png)

## Architecture and training

Four blocks of `Conv1D → BatchNorm → ReLU → MaxPool` (32/64/128/256 filters, kernels
16/8/8/8), then two fully connected layers to a single logit. ~1.4 M parameters, adapted to
this binary two-detector task from the four-class network of Qiu et al. (2023). AdamW with
cosine warm restarts, dropout 0.3, time-reversal augmentation at p = 0.5,
`BCEWithLogitsLoss`.

Trained on an NVIDIA T4 at [CESGA](https://www.cesga.es) under Slurm; the job scripts for
the full pipeline (dataset generation, merge and validation, training, evaluation) are in
[`slurm/`](slurm/).

## Layout

```
demo.py            Detect GW150914 from GWOSC (start here)
src/tfg_gw/        The pipeline: strain fetching, waveforms, injection,
                   conditioning, dataset assembly, model, training, evaluation
tools/             Dataset merge and 16-check dataset validation
tests/             105 unit tests, no network or GPU access required
checkpoint/        Trained weights (16 MB)
results/           Evaluation summaries as JSON, plus the figures above
slurm/             Job scripts for the HPC pipeline
```

Run the tests with:

```bash
PYTHONPATH=src python -m pytest tests/
```

`requirements.txt` pins the versions used; `requirements.lock.txt` is the exact frozen
environment, including the CUDA build of PyTorch.

## Scope and limitations

Deliberately narrow, so that every piece could be validated end to end:

- **Binary black holes only** — no neutron-star mergers, which need tidal waveforms and a
  longer window.
- **O1 and O2** — the runs containing the ten classic GWTC-1 events.
- **Two detectors** — no Virgo.
- **No matched-filter baseline.** The network is evaluated on its own terms (efficiency at
  fixed false-alarm rate, real-event recovery), not against the production LIGO pipelines.
- **CAT1 data-quality vetoes only.** Stricter vetoes would remove more of the glitches that
  survive into the background.
- Detection is by score amplitude; as shown above, merger-time localisation is coarse.

## Data credits and licence

Strain data from the [Gravitational Wave Open Science Center](https://gwosc.org), a service
of the LIGO Scientific Collaboration, the Virgo Collaboration and KAGRA. LIGO is funded by
the U.S. National Science Foundation.

- Abbott et al., *Observation of Gravitational Waves from a Binary Black Hole Merger*,
  PRL 116, 061102 (2016)
- Abbott et al., *GWTC-1: A Gravitational-Wave Transient Catalog*, PRX 9, 031040 (2019)
- Qiu et al., *Deep learning detection of gravitational waves from neutron star–black hole
  mergers* (2023) — the architecture this network is adapted from

Code released under the MIT licence (see [`LICENSE`](LICENSE)). Built as an undergraduate
final-year project in physics.
