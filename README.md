# Gravitational-wave detection with a 1D CNN

This is a convolutional network that finds binary-black-hole mergers in raw LIGO strain,
without a template bank and without matched filtering. It takes two seconds of whitened
data from Hanford and Livingston and returns a single number.

I trained it on real detector noise from the O1 and O2 observing runs with simulated
waveforms injected into it. Thresholded at twelve false alarms per year, it recovers seven
of the ten binary-black-hole events in the GWTC-1 catalogue, GW150914 among them.

The parts I find most worth reading are the two failure analyses: [why the first version of
the dataset produced a network that looked good and detected badly](#why-the-first-version-didnt-work),
and [what the three missed events have in common](#the-three-it-misses).

## See it work

```bash
git clone https://github.com/Hugopeb/gw-cnn-detection
cd gw-cnn-detection
pip install -r requirements.txt
PYTHONPATH=src python demo.py
```

The demo pulls 64 seconds of public strain around GW150914 from [GWOSC](https://gwosc.org),
conditions it exactly as the network was trained, then slides a two-second window across
the event and scores every position. It runs on CPU in about two minutes, nearly all of it
download time.

```
peak logit       35.19
threshold z*     6.844
verdict          DETECTED  (5.1x the threshold)
```

![GW150914 detection](results/figures/demo_gw150914.png)

The chirp is visible by eye in the top panel, in both detectors, just before t = 0. The
bottom panel is the network's output as the window slides across it.

The two symmetric peaks are not an artefact. During training the merger was always placed
1.6–1.9 s into the 2 s window — close to the trailing edge — and time-reversal augmentation
was applied with probability 0.5, which mirrors that to the leading edge. The network
therefore learned to expect a chirp near *an* edge and never saw one in the middle. It
fires when the window is positioned to put the merger there, and goes firmly negative when
the merger sits dead centre. The practical consequence is worth stating plainly: this model
detects well but localises coarsely, and the position of the peak should not be read as an
estimate of the merger time.

## The data

Everything the network sees is real detector noise, not a Gaussian simulation. That matters
more than it sounds: LIGO noise is full of transient artefacts, and a network trained on
synthetic noise learns a much easier problem than the real one.

Each sample is two seconds sampled at 4096 Hz from both detectors, so the input is shaped
`(2, 8192)`. Conditioning is whitening against the segment's own Welch PSD followed by a
30–512 Hz bandpass. Signals are IMRPhenomD binary-black-hole waveforms with component
masses between 5 and 95 M☉, projected through each detector's antenna pattern from an
isotropically sampled sky position. Injected SNR follows a triangular distribution over
[4, 20] peaking at 5, which deliberately loads the training set with hard, quiet examples.

The ten GWTC-1 events are excluded from the training data and used only for evaluation.

## Why the first version didn't work

The obvious way to build this dataset is with two classes: signal present in both
detectors, versus noise in both. That version reached a validation AUC of 0.98 and was
still a poor detector, for a reason that only becomes visible when you look at what scores
highest on pure noise.

The loudest false alarms were all **glitches in a single detector**. One scored 92.85, with
`max|H1| = 55.4` against `max|L1| = 1.8`: a violent transient in Hanford and essentially
nothing in Livingston. A real gravitational wave has to appear in both detectors, so a
single-detector transient is exactly what coincidence between them is supposed to throw
away. But nothing in that training set ever taught the network as much. Given only "loud in
both" and "quiet in both" to tell apart, the shortcut *loud means signal* separates the
training data perfectly, and the network had no reason to learn anything better.

So the fix was to supply the missing case: a chirp injected into **one detector only**, with
pure noise in the other, labelled negative. The task stays binary, and the composition
becomes 50 % signal, 25 % noise, 25 % single-detector glitch. Nothing about the
architecture, the optimiser or the training loop changed.

![Anatomy of the three sample types](results/figures/sample_anatomy.png)

The result is a `glitch_rejection_rate` of **1.00** — every single-detector glitch in the
test set rejected — and a background tail clean enough to set a usable threshold on.

## Results

The threshold is calibrated on held-out background so that the false-alarm rate comes out
at 12 per year, roughly one a month. That rate is rarer than 50 hours of background can
sample directly, so the background is extended with **time-slides**: pairing `H1[i]` with
`L1[(i+k)]` across 150 non-physical offsets manufactures accidental coincidences and
multiplies the effective background by about 150, to ≈0.86 years. The threshold is then
read straight off the empirical tail rather than extrapolated out of it. This is standard
practice in LIGO searches.

| | |
|---|---|
| Validation AUC | 0.9604 |
| Threshold at FAR = 12/yr | z\* = 6.844 (90 % bootstrap CI [6.659, 7.270]) |
| Detection efficiency at z\* | 47.0 % |
| Single-detector glitch rejection | 1.00 |
| GWTC-1 events recovered | **7 / 10** |

An event counts as detected when its peak logit clears z\*. The efficiency figure is
measured across the whole injected SNR range [1, 20], which includes signals far too weak
for any method to find, so the per-bucket breakdown is the more honest way to read it:

| Injected SNR | [4,6) | [6,8) | [8,10) | [10,15) | [15,20) |
|---|---|---|---|---|---|
| Recall | 0.8 % | 8.5 % | 30.7 % | 71.9 % | 89.2 % |

![Efficiency vs SNR](results/figures/efficiency_vs_snr.png)

![GWTC-1 events](results/figures/gwtc1_scatter.png)

## The three it misses

GW151012, GW151226 and GW170818 fall below threshold. They fail for two quite different
reasons, and separating them says more about the model than the headline number does.

### GW170818: a single-detector event, which is exactly what the network rejects

**GW170818 is, as far as these two detectors are concerned, a single-detector event.** It
arrived almost entirely in Livingston, and the strain speaks for itself — the chirp is
plainly there in L1 and indistinguishable from noise in H1, with GW150914 below for
comparison:

![GW170818 against GW150914](results/figures/gw170818_strain.png)

That is structurally identical to the glitches described above: loud in one channel,
nothing in the other. Which is precisely the pattern the network was taught to reject. The same
mechanism that fixed the false-alarm problem also rejects this real event, and the two are
not separable — a coincidence requirement cannot distinguish a genuine signal that only one
detector saw from a glitch that only one detector saw. It is a real limitation of the
two-detector approach, and the honest answer to it is a third detector: Virgo also observed
GW170818, which is how the LIGO–Virgo analysis recovered it.

### GW151012 and GW151226: SNR and chirp mass

The other two are ordinary threshold misses. GW151012 has a network SNR of 10.0, the lowest
of the ten and close to the bottom of the range the network was trained on. GW151226 has
the lightest chirp mass of the three at 9.7 M☉ in the detector frame.

Detectability turns out to depend on both quantities together, and the dependence is
measurable. Fitting a logistic model to the 5 000 test signals gives

```
log-odds(detection) = 0.494 * SNR + 1.427 * ln(M_chirp)
```

Adding the mass term drops the log-loss from 1801 to 1669, so it carries real information.
The iso-efficiency contours run diagonally: **halving the chirp mass costs roughly two units
of SNR.** Lighter systems chirp for longer at lower amplitude, and less of that signal ends
up inside the 30–512 Hz band the network is given.

Two real events make the trade-off concrete. GW170608 has a *lighter* chirp mass than
GW151226 — 8.5 against 9.7 M☉ — and is detected anyway, because it arrives with 1.9 more
units of SNR. Taking the fitted model at face value, it predicts 5.7 detections out of ten
with a 90 % interval of 3 to 8; seven were observed. There is no anomaly here to explain.

![Efficiency across SNR and chirp mass](results/figures/efficiency_2d.png)

One thing this does suggest as an experiment. The training prior samples component masses
uniformly in [5, 95] M☉, which leaves the low-chirp-mass rows thinly covered — 155
injections in the cell GW151226 falls into, against more than a thousand in the
best-covered cells:

![Training coverage](results/figures/train_coverage.png)

I would not read that as the cause of the miss, and the same figure shows why: GW170608 sits
in an even thinner cell, 126 injections, and is detected. Sample count and physical
difficulty are confounded along the mass axis — light systems are both rarer in this prior
and intrinsically harder — and this data cannot separate them. **The way to find out is to
retrain with a prior that samples low chirp masses more heavily and see whether the light
rows improve.** That is the obvious next experiment and it has not been run.

## Architecture and training

Four blocks of `Conv1D → BatchNorm → ReLU → MaxPool` with 32/64/128/256 filters and kernels
of 16/8/8/8, then two fully connected layers down to a single logit — about 1.4 M
parameters. It is adapted from the four-class network of Qiu et al. (2023) to this binary,
two-detector problem. AdamW with cosine warm restarts, dropout 0.3, time-reversal
augmentation at p = 0.5, `BCEWithLogitsLoss`.

Training ran on an NVIDIA T4 at [CESGA](https://www.cesga.es) under Slurm. The job scripts
for the whole pipeline — dataset generation, merge and validation, training, evaluation —
are in [`slurm/`](slurm/).

## Layout

```
demo.py            Detect GW150914 from GWOSC (start here)
src/tfg_gw/        The pipeline: strain fetching, waveform generation, injection,
                   conditioning, dataset assembly, model, training, evaluation
tools/             Dataset merge, and a 16-check dataset validation suite
tests/             105 unit tests; no network access or GPU required
scripts/           The code that produces every figure in this README
checkpoint/        Trained weights (16 MB)
results/           Evaluation summaries as JSON, the per-sample score dumps
                   the analysis above is built on, and the figures
slurm/             Job scripts for the HPC pipeline
```

```bash
PYTHONPATH=src python -m pytest tests/      # 105 passed
PYTHONPATH=src python scripts/plot_efficiency_2d.py
```

`requirements.txt` pins the versions used. `requirements.lock.txt` is the exact frozen
environment, including the CUDA build of PyTorch.

## Scope and limitations

The scope was kept deliberately narrow so that every stage could be validated end to end:

- **Binary black holes only.** Neutron-star mergers need tidal waveforms and a longer
  window.
- **O1 and O2**, the runs containing the ten classic GWTC-1 events.
- **Two detectors.** No Virgo — with the consequence for GW170818 described above.
- **No matched-filter baseline.** The network is evaluated on its own terms, by efficiency
  at a fixed false-alarm rate and by real-event recovery, not against the production LIGO
  pipelines.
- **CAT1 data-quality vetoes only.** Stricter vetoes would remove more of the glitches that
  survive into the background.
- Detection is by score amplitude alone; as shown in the demo, merger-time localisation is
  coarse.

## Data credits and licence

Strain data from the [Gravitational Wave Open Science Center](https://gwosc.org), a service
of the LIGO Scientific Collaboration, the Virgo Collaboration and KAGRA. LIGO is funded by
the U.S. National Science Foundation.

- Abbott et al., *Observation of Gravitational Waves from a Binary Black Hole Merger*,
  PRL 116, 061102 (2016)
- Abbott et al., *GWTC-1: A Gravitational-Wave Transient Catalog of Compact Binary Mergers*,
  PRX 9, 031040 (2019)
- Qiu et al., *Deep learning detection of gravitational waves from neutron star–black hole
  mergers* (2023), the architecture this network is adapted from

Code released under the MIT licence — see [`LICENSE`](LICENSE). Written as an undergraduate
final-year physics project.
