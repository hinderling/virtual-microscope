# Transmitted-Light Optics Engine & Modular Microscopes

![Physical optical fields (OPD, Absorbance, Scatter) transformed into Brightfield, Phase, DIC, and Darkfield](optics/cardio_abstract.png)

*Cardiomyocyte syncytium (`cardio`): a specimen's three physical optical fields (**OPD**, **Absorbance**, **Scatter**) are synthesized on the fly into **Brightfield**, **Phase Contrast**, **Nomarski DIC**, and **Darkfield** by the microscope rig's `TransmittedOpticsEngine`.*

Instead of baking a single contrast mode into each simulation, `virtual-microscope` separates **specimen optical properties** from **microscope condenser and illumination optics**. Every microscopy backend exposes a lightweight physical `OpticalPathField` for the current viewport, and the rig's `TransmittedOpticsEngine` transforms that same field on the fly into **Brightfield**, **Phase Contrast**, **Nomarski DIC**, or **Darkfield** — alongside FPbase-calibrated **Fluorescence** via `SpectralTransferEngine`.

## How It Works

Each sample computes up to four 2D physical fields at viewport resolution:

| Field | Symbol | Physical Meaning |
|---|---|---|
| `opd` | $\phi(x, y)$ | Optical path difference (refractive index $\times$ thickness) relative to the surrounding medium |
| `absorb` | $A(x, y)$ | Broadband optical density (Beer-Lambert attenuation, e.g. melanin, nucleoli, necrotic cores) |
| `scatter` | $S(x, y)$ | High-angle Mie/Rayleigh scatter density (e.g. lipid droplets, granules, cell walls, debris) |
| `rgb_absorb` *(optional)* | $A_{\text{RGB}}(x, y)$ | Chromatic absorption for stained specimens (H&E, Wright-Giemsa, iodine, pigmented pollen) |

When the top **`TransmittedLED`** is active on a `MicroscopeRig`, `TransmittedOpticsEngine` reads the **`Condenser`** device state and synthesizes the selected contrast modality (typically **4–14 ms/frame** at `512×512` on CPU):

- **Brightfield**: Combines Beer-Lambert transmission $\exp(-A)$ (or chromatic $\exp(-A_{\text{RGB}})$ for stained slides) with refractive edge attenuation and an odd **Transport-of-Intensity (TIE)** defocus term proportional to $\Delta z \cdot \nabla^2 \phi$. Unstained specimens are authentically glassy and low-contrast at exact focus (`z = 0`), while slight defocus brings out Becke refraction fringes whose polarity flips between over-focus and under-focus.
- **Phase Contrast (Zernike)**: Separates the optical path field into a low-pass surround wave (representing the finite-width phase ring annulus) and a diffracted sample wave. Phase-dense interiors (nuclei, bacteria, embryos, droplets) appear phase-dark while refractive boundaries automatically form bright outer Zernike halos.
- **Nomarski DIC**: Computes a dual-scale directional shear derivative $\partial_{\vec{s}}\phi$ along the condenser's `DICAngle` (configurable `0–360°`) combined with optical absorption, producing 3D bas-relief shading.
- **Darkfield**: Blocks the direct transmitted beam so only high-spatial-frequency phase gradients $|\nabla \phi|$ and high-angle scatterers $S(x, y)$ enter the objective NA, illuminating cell membranes, flagella, granules, and walls against a dark background.

For epifluorescence, the bottom **`EpiLED`** and **`Filter Wheel`** drive `SpectralTransferEngine` (300–800 nm FPbase excitation/emission curves, dichroics, filter bandpasses, and sCMOS QE), computing exact channel brightness, spectral bleed-through (with same-timestamp caching), and realistic dark sCMOS read noise on unmatched channels.

## Usage

Load any reusable hardware `.cfg` rig preset (`inverted_widefield`, `inverted_widefield_dmd`, `inverted_brightfield`), mount or hot-swap samples without reloading devices, and switch channels via standard `pymmcore-plus` configs:

```python
from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.celegans import create_sim

rig = MicroscopeRig.from_preset("inverted_widefield")
rig.mount(create_sim(seed=0))

bf = rig.snap_channel("Brightfield")
phase = rig.snap_channel("Phase")
dic = rig.snap_channel("DIC")
darkfield = rig.snap_channel("Darkfield")
gfp = rig.snap_channel("GFP")

# Hot-swap another sample onto the exact same hardware rig
from virtual_microscope.backends.volvox import create_sim as create_volvox
rig.mount(create_volvox(seed=0))
volvox_dic = rig.snap_channel("DIC")
```

---

## Additional Examples

*(Figures: `python scripts/generate_optics_figures.py`.)* Each figure below shows the same specimen state rendered through `MicroscopeRig.from_preset("inverted_widefield")` across **Brightfield**, **Phase**, **DIC**, **Darkfield**, and a **Fluorescence** composite.

### Wound Healing (MDCK Monolayer — DAPI + E-cadherin)

![Wound healing across Brightfield, Phase, DIC, Darkfield, and Fluorescence](optics/wound_healing.png)

### Bacteria (*E. coli* Microcolonies — GFP + DAPI)

![Bacteria across Brightfield, Phase, DIC, Darkfield, and Fluorescence](optics/bacteria.png)

### *Volvox carteri* (Chlorophyll + Pherophorin ECM)

![Volvox across Brightfield, Phase, DIC, Darkfield, and Fluorescence](optics/volvox.png)

### Histology (H&E Tissue Section — Hematoxylin + Eosin)

![Histology across Brightfield, Phase, DIC, Darkfield, and Fluorescence](optics/histology.png)

### *C. elegans* (Pan-Neuronal GFP + Body-Wall mCherry)

![C. elegans across Brightfield, Phase, DIC, Darkfield, and Fluorescence](optics/celegans.png)
