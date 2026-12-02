# Convolutional neural networks for gravitational-wave detection

**Undergraduate thesis in Physics · Hugo Pereira Brea · Universidade de Santiago de Compostela, 2026**<br>
Supervised by José D. Edelstein

<a href="TFG_Hugo_Pereira_Brea.pdf"><img src="docs/cover.png" alt="Cover of the thesis" width="200" align="right"></a>

### 📄 [Read the thesis (PDF, 28 pages, in Spanish)](TFG_Hugo_Pereira_Brea.pdf)

*Redes neuronales convolucionales aplicadas a la detección de ondas gravitacionales*

Gravitational waves are traditionally detected through matched filtering, a computationally
expensive method that compares candidate signals against an extensive template bank. The
thesis explores a deep-learning alternative: a convolutional neural network that detects
binary-black-hole mergers in real LIGO noise. At a false-alarm rate of 12 per year, it
recovers 7 of the 10 binary-black-hole events in the GWTC-1 catalogue.

<br clear="right">

## What's in the thesis

| Chapter | Page | |
|---|---|---|
| 2. Gravitational waves | 2 | From linearised general relativity to the wave equation, the TT gauge and geodesic deviation |
| 3. Detector noise and the detection problem | 11 | Statistics of the noise, spectral density estimation, LIGO noise and whitening |
| 4. Methodology | 16 | Building the dataset, conditioning the signal, the network and its training |
| 5. Results | 22 | Detection efficiency and recovery of the real GWTC-1 events |
| 6. Conclusions and future work | 24 | What the network achieves, where it falls short, and next steps: spin, neutron-star mergers, the O3 and O4 runs and new architectures |

![GWTC-1 events](results/figures/gwtc1_scatter.png)

## The code

This repository also holds the code behind the thesis. To run the network on GW150914, the
first gravitational wave ever detected:

```bash
git clone https://github.com/Hugopeb/gw-cnn-detection
cd gw-cnn-detection
pip install -r requirements.txt
PYTHONPATH=src python demo.py
```

The dataset, the architecture, the full results and the analysis of the three missed events
are documented in [`docs/CODE.md`](docs/CODE.md).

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

Code released under the MIT licence — see [`LICENSE`](LICENSE). The thesis,
[`TFG_Hugo_Pereira_Brea.pdf`](TFG_Hugo_Pereira_Brea.pdf), is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
