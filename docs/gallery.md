# Virtual Microscope — Backend Gallery

Showcase images and short descriptions for **34** backends. Run `python scripts/generate_movies.py` locally to render showcase MP4 movies.

Dynamics: ![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![static](https://img.shields.io/badge/static-CBCBCC)
Available imaging channels: ![channel](https://img.shields.io/badge/channel-ADD3FF)
Extra hardware devices: ![device](https://img.shields.io/badge/device-DBC8FF)

---

## bacteria

*E. coli (rod-shaped bacteria) — Phase-contrast + epifluorescence*

Simulates rod-shaped bacteria with growth and division dynamics. Supports SLM-based optogenetic stimulation and temperature control.

<p style="display:flex;gap:4px"><img src="gallery/frames/bacteria_01.png" width="24%"> <img src="gallery/frames/bacteria_02.png" width="24%"> <img src="gallery/frames/bacteria_03.png" width="24%"> <img src="gallery/frames/bacteria_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![GFP](https://img.shields.io/badge/GFP-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF)

**Experiment guide:** Seed a population of bacteria and watch them grow and divide. Use phase-contrast for morphology and GFP/DAPI for fluorescence markers. Apply SLM masks to trigger optogenetic stimulation in specific regions. Raise temperature to accelerate growth or cool to 4°C to arrest division.

**Devices:** SLM — Activates bPAC optogenetic tool in illuminated cells, increasing cAMP | Temperature — Growth rate scales with temperature; 4°C arrests division, 42°C is heat shock

**Parameters:** `n_cells` (Initial cell count (default 30)) · `world_size` (World size in pixels (default 512))

## blood_smear

*Peripheral blood smear (Wright-Giemsa stain) — Brightfield histology (RGB output)*

Simulates a stained peripheral blood smear with RBCs, WBCs, and platelets. Supports abnormal morphologies and rouleaux formation.

<p style="display:flex;gap:4px"><img src="gallery/frames/blood_smear_01.png" width="24%"> <img src="gallery/frames/blood_smear_02.png" width="24%"> <img src="gallery/frames/blood_smear_03.png" width="24%"> <img src="gallery/frames/blood_smear_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![wright-giemsa](https://img.shields.io/badge/wright--giemsa-ADD3FF) ![nuclei-aid](https://img.shields.io/badge/nuclei--aid-ADD3FF) ![membrane-aid](https://img.shields.io/badge/membrane--aid-ADD3FF)

**Experiment guide:** A fixed, stained peripheral blood smear. Navigate the slide to find RBCs, WBCs (neutrophils, lymphocytes, monocytes), and platelets. Switch between composite Wright-Giemsa view and auxiliary channels highlighting nuclei or membranes. Useful for training automated differential white-cell counters and detecting abnormal morphologies.

**Parameters:** `n_rbc` (Red blood cell count (default 800)) · `n_wbc` (White blood cell count (default 15)) · `abnormal_rbc` (Dict of abnormality fractions (e.g. sickle, target)) · `rouleaux_fraction` (Fraction of RBCs in rouleaux stacks (default 0.0))

## calcium

*Epithelial monolayer with GCaMP calcium reporter — Phase-contrast + epifluorescence*

Simulates calcium wave propagation across an epithelial cell monolayer. Features GCaMP reporter with SLM-triggered stimulation and temperature control.

<p style="display:flex;gap:4px"><img src="gallery/frames/calcium_01.png" width="24%"> <img src="gallery/frames/calcium_02.png" width="24%"> <img src="gallery/frames/calcium_03.png" width="24%"> <img src="gallery/frames/calcium_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![GCaMP](https://img.shields.io/badge/GCaMP-ADD3FF) ![E-cadherin](https://img.shields.io/badge/E--cadherin-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![SLM-Mode](https://img.shields.io/badge/SLM--Mode-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe calcium wave propagation across a cell monolayer using the GCaMP fluorescent reporter. Use SLM masks to trigger calcium release at specific locations and watch the wave spread through gap junctions. Switch SLM-Mode between stimulation and spatial-filter illumination. Temperature modulates wave speed and excitability.

**Devices:** SLM — Triggers calcium release in illuminated cells, initiating a propagating wave | SLM-Mode — Toggles between optogenetic stimulation and spatial-filter illumination | Temperature — Higher temperature increases wave speed and cell excitability

**Parameters:** `n_cells` (Number of cells in the monolayer (default 200)) · `grid_size` (Simulation grid size in pixels (default 512)) · `Du` (Calcium diffusion coefficient (default 5.0))

## cardio

*iPSC-derived cardiomyocytes — Phase-contrast + epifluorescence*

Simulates beating cardiomyocytes with calcium transients and arrhythmia. Supports SLM pacing, temperature control, and perfusion.

<p style="display:flex;gap:4px"><img src="gallery/frames/cardio_01.png" width="24%"> <img src="gallery/frames/cardio_02.png" width="24%"> <img src="gallery/frames/cardio_03.png" width="24%"> <img src="gallery/frames/cardio_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![GCaMP](https://img.shields.io/badge/GCaMP-ADD3FF) ![cell-junctions](https://img.shields.io/badge/cell--junctions-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe beating cardiomyocytes with calcium transients visualised via GCaMP. Normal cells beat synchronously; a fraction exhibit arrhythmic pacing. Use SLM to optically pace specific regions and restore synchrony. Perfusion delivers drugs (e.g. isoproterenol) that alter beat rate. Temperature affects contraction frequency.

**Devices:** SLM — Optically paces illuminated cells, overriding their intrinsic rhythm | Temperature — Beat frequency scales with temperature (Q10 ≈ 2) | Perfusion — Delivers chronotropic drugs that increase or decrease beat rate

**Parameters:** `n_cells` (Number of cardiomyocytes (default 300)) · `normal_freq` (Normal beating frequency in Hz (default 1.0)) · `arrhythmia_fraction` (Fraction of cells with arrhythmic pacing (default 0.12))

## celegans

*C. elegans (nematode worm) — DIC + epifluorescence*

Simulates a crawling C. elegans nematode with sinusoidal body bending. Features pharyngeal GFP and body-wall mCherry with temperature, perfusion, and electrode control.

<p style="display:flex;gap:4px"><img src="gallery/frames/celegans_01.png" width="24%"> <img src="gallery/frames/celegans_02.png" width="24%"> <img src="gallery/frames/celegans_03.png" width="24%"> <img src="gallery/frames/celegans_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![DIC](https://img.shields.io/badge/DIC-ADD3FF) ![GFP-pharynx](https://img.shields.io/badge/GFP--pharynx-ADD3FF) ![mCherry-body](https://img.shields.io/badge/mCherry--body-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Track a crawling C. elegans nematode with sinusoidal body bending. Use DIC for body morphology, GFP-pharynx for the feeding organ, and mCherry-body for body-wall muscle. Temperature affects crawling speed; perfusion can deliver paralytic agents (e.g. levamisole).

**Devices:** Temperature — Crawling speed scales with temperature; low temperature slows locomotion | Perfusion — Delivers paralytic agents or nutrients affecting worm behaviour

**Parameters:** `worm_length` (Worm body length in pixels (default 250)) · `worm_width` (Worm body width in pixels (default 18)) · `speed` (Crawling speed in px/s (default 40))

## cleavage_furrow

*Dividing cells in cytokinesis (post-anaphase) — Brightfield + myosin-mRFP fluorescence*

12 dividing cells starting at anaphase + 1 frame.  Each cell has an equatorial actomyosin contractile ring that constricts at ~0.3 px/step (modelling 2-4 um/min ingression per Mabuchi 1994 / Carvalho 2009).  BF channel shows phase-contrast dividing cells pinching smoothly into organic dumbbells with bright phase halos, granular cytoplasm, and reforming daughter nuclei; myosin-mRFP channel shows a faint cortical myosin rim and a bright contractile ring whose intensity peaks mid-ingression then fades at scission (Schroeder 1968).

<p style="display:flex;gap:4px"><img src="gallery/frames/cleavage_furrow_01.png" width="24%"> <img src="gallery/frames/cleavage_furrow_02.png" width="24%"> <img src="gallery/frames/cleavage_furrow_03.png" width="24%"> <img src="gallery/frames/cleavage_furrow_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![myosin](https://img.shields.io/badge/myosin-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF)

**Experiment guide:** Acquire a 60-frame timelapse at 10x or 20x.  Detect rings per frame (myosin channel — bright thin ring per cell — is the cleanest readout); link nearest-neighbour and fit a circle/ellipse to read the ring radius.  Per-cell quantities:
  - ingression rate dR/dt (px/step) from the ring-radius     timeseries
  - time-to-scission (ring radius < 10% R_equator)
  - drug response: 100% rate suppression under Perfusion=Drug     (blebbistatin); ~50% reduction under Drug_B (Y-27632).
  - Q10 ~ 2.3 on rate when Temperature is varied.

**Devices:** Perfusion — Drug (blebbistatin, myosin II inhibitor): ingression rate -> 0 (rings stall); Drug_B (Y-27632, ROCK inhibitor): ingression rate scaled to 0.5x; Wash: drug cleared and ingression resumes. | Temperature — Q10 = 2.3, reference 20 deg C (room temp / device default). T=30 -> 2.3x base rate; T=10 -> 0.43x base rate.  Mesophilic actomyosin.

**Parameters:** `n_cells` (Number of dividing cells (default 12)) · `base_ingression_rate_px` (Mean ring-closure rate per step in world px (default 0.30)) · `ingression_rate_jitter` (Per-cell rate spread (default 0.08)) · `ring_initial_fraction` (ring_radius/R_equator at t=0 (default 0.95)) · `scission_fraction` (ring_radius/R_equator threshold for completion (default 0.10)) · `myosin_peak_fraction` (Fraction at which myosin signal peaks (default 0.50)) · `q10` (Temperature Q10 on rate (default 2.3)) · `ref_temperature_c` (Reference temperature for Q10 (default 20)) · `seed` (RNG seed)

## colony_counter

*Bacterial colony plate (agar) — Brightfield plate imaging*

Simulates bacterial colony plates for colony counting assays. Supports spread/streak plate types with optional blue-white screening and GFP.

<p style="display:flex;gap:4px"><img src="gallery/frames/colony_counter_01.png" width="24%"> <img src="gallery/frames/colony_counter_02.png" width="24%"> <img src="gallery/frames/colony_counter_03.png" width="24%"> <img src="gallery/frames/colony_counter_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![plate-image](https://img.shields.io/badge/plate--image-ADD3FF) ![blue-channel](https://img.shields.io/badge/blue--channel-ADD3FF) ![gfp-channel](https://img.shields.io/badge/gfp--channel-ADD3FF) ![Channel](https://img.shields.io/badge/Channel-DBC8FF)

**Experiment guide:** A bacterial colony plate viewed from above. Count colonies on spread or streak plates, with optional blue-white screening (lacZ) or GFP fluorescence. Useful for training colony-counting algorithms and studying plating efficiency, satellite colonies, and zone-of-inhibition assays.

**Parameters:** `n_colonies` (Number of colonies (default 200)) · `plate_type` (Plate type: 'spread' or 'streak' (default 'spread')) · `staining` (Optional staining: 'blue-white', 'gfp', or None)

## dictyostelium

*Dictyostelium discoideum (social amoeba) — Dark-field + epifluorescence*

Simulates Dictyostelium discoideum chemotaxis with cAMP wave relay. Features pacemaker-driven aggregation with SLM stimulation and temperature control.

<p style="display:flex;gap:4px"><img src="gallery/frames/dictyostelium_01.png" width="24%"> <img src="gallery/frames/dictyostelium_02.png" width="24%"> <img src="gallery/frames/dictyostelium_03.png" width="24%"> <img src="gallery/frames/dictyostelium_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![dark-field](https://img.shields.io/badge/dark--field-ADD3FF) ![GFP](https://img.shields.io/badge/GFP-ADD3FF) ![cAMP-reporter](https://img.shields.io/badge/cAMP--reporter-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF)

**Experiment guide:** Watch Dictyostelium amoebae aggregate via cAMP chemotaxis. Pacemaker cells emit periodic cAMP pulses that are relayed outward as spiral waves, guiding cells toward aggregation centres. Use SLM to create artificial cAMP sources and redirect streaming. Temperature modulates relay kinetics and aggregation speed.

**Devices:** SLM — Creates artificial cAMP point sources in illuminated regions | Temperature — Modulates cAMP relay kinetics and cell motility speed

**Parameters:** `n_cells` (Number of amoebae (default 100)) · `n_pacemakers` (Number of pacemaker cells (default 3)) · `relay_radius` (cAMP relay radius in pixels (default 40))

## erk_ktr

*Multi-well adherent cells with optoFGFR + ERK-KTR translocation reporter — Phase-contrast + 3-channel epifluorescence + SLM projection*

Simulates a multi-well culture of crawling cells expressing the optoFGFR optogenetic actuator (mVenus), an ERK-KTR nuclear-to-cytosolic translocation biosensor (mScarlet3), and an H2B nuclear marker (miRFP670), with a projected CyanStim SLM light path for closed-loop feedback control.

<p style="display:flex;gap:4px"><img src="gallery/frames/erk_ktr_01.png" width="24%"> <img src="gallery/frames/erk_ktr_02.png" width="24%"> <img src="gallery/frames/erk_ktr_03.png" width="24%"> <img src="gallery/frames/erk_ktr_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![miRFP](https://img.shields.io/badge/miRFP-ADD3FF) ![mVenus](https://img.shields.io/badge/mVenus-ADD3FF) ![mScarlet](https://img.shields.io/badge/mScarlet-ADD3FF) ![CyanStim](https://img.shields.io/badge/CyanStim-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![NewExperiment](https://img.shields.io/badge/NewExperiment-DBC8FF)

**Experiment guide:** Cells crawl inside rounded-square wells with contact inhibition and retraction fibres. Segment nuclei in miRFP (H2B-miRFP670), read out pathway activity via the cytoplasm-to-nucleus (C/N) ratio of ERK-KTR in mScarlet (bright nuclei when resting, exporting to the cytoplasm after stimulation), inspect optoFGFR expression in mVenus, and deliver spatially patterned blue light pulses through the SLM in the CyanStim channel. Use sim.well_positions to visit multiple wells and sim.slm_affine for DMD calibration exercises.

**Devices:** SLM — Delivers patterned blue stimulation light in the CyanStim channel, activating optoFGFR to trigger ERK-KTR nuclear export and directed protrusion/migration | NewExperiment — Resets or recreates the cell population with a fresh deterministic seed

**Parameters:** `n_cells` (Cell density per 10x field of view (default 20)) · `n_wells` (Number of wells or (nx, ny) grid (default 2)) · `well_size` (Side length of each rounded-square well in um (default 2048)) · `base_radius` (Mean cell radius in um (default 20))

## fibroblast

*Adherent fibroblasts (primary or cell line) — Brightfield + epifluorescence*

Simulates adherent fibroblasts with actin stress fibres and focal adhesions. Supports temperature, perfusion, and mechanical stretch.

<p style="display:flex;gap:4px"><img src="gallery/frames/fibroblast_01.png" width="24%"> <img src="gallery/frames/fibroblast_02.png" width="24%"> <img src="gallery/frames/fibroblast_03.png" width="24%"> <img src="gallery/frames/fibroblast_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![phalloidin](https://img.shields.io/badge/phalloidin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Stretch](https://img.shields.io/badge/Stretch-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe adherent fibroblasts with actin stress fibres (phalloidin) and nuclear staining (DAPI). Apply mechanical stretch to study cytoskeletal remodelling. Perfusion delivers cytochalasin-D or latrunculin-A to disrupt the actin network. Temperature affects cell spreading and migration.

**Devices:** Temperature — Higher temperature increases cell spreading and migration speed | Perfusion — Delivers actin-disrupting drugs (CytoD, LatA) that dissolve stress fibres | Stretch — Applies uniaxial mechanical stretch, reorienting stress fibres perpendicular to strain

**Parameters:** `n_cells` (Number of fibroblasts (default 8)) · `world_size` (World size in pixels (default 512))

## fish

*Tissue section with FISH probes — Phase-contrast + epifluorescence*

Simulates fluorescence in situ hybridisation (FISH) with punctate probe signals in nuclei. Supports gene amplification and deletion with temperature, perfusion, and electrode.

<p style="display:flex;gap:4px"><img src="gallery/frames/fish_01.png" width="24%"> <img src="gallery/frames/fish_02.png" width="24%"> <img src="gallery/frames/fish_03.png" width="24%"> <img src="gallery/frames/fish_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![fish-channel](https://img.shields.io/badge/fish--channel-ADD3FF) ![fish-green-channel](https://img.shields.io/badge/fish--green--channel-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Examine fluorescence in situ hybridisation (FISH) signals in an epithelial tissue section. Each nucleus contains punctate probe signals indicating gene copy number. A fraction of cells show amplification (extra copies forming tight HSR clusters) or deletion (fewer copies). Useful for training HER2-FISH scoring algorithms.

**Devices:** Temperature — No biological effect (static specimen); adjusts thermal noise | Perfusion — No biological effect on fixed tissue | Electrode — No biological effect on fixed tissue

**Parameters:** `n_cells` (Number of cells in the tissue section (default 40)) · `locus_copies` (Normal gene copy number (default 2)) · `amplified_fraction` (Fraction of cells with gene amplification (default 0.15))

## fucci

*Epithelial cells with FUCCI2 + H2B-miRFP670 chromatin reporter — Phase-contrast + 3-color epifluorescence*

Simulates 3-color FUCCI2 cell-cycle reporter with mCherry-Cdt1 (G1), mVenus-Geminin (S/G2/M), and far-red H2B-miRFP670 chromatin/mitosis dynamics. Features continuous prophase-to-telophase chromosome segregation, configurable phase durations, temperature, and perfusion.

<p style="display:flex;gap:4px"><img src="gallery/frames/fucci_01.png" width="24%"> <img src="gallery/frames/fucci_02.png" width="24%"> <img src="gallery/frames/fucci_03.png" width="24%"> <img src="gallery/frames/fucci_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![mCherry-Cdt1](https://img.shields.io/badge/mCherry--Cdt1-ADD3FF) ![mVenus-Geminin](https://img.shields.io/badge/mVenus--Geminin-ADD3FF) ![H2B-miRFP670](https://img.shields.io/badge/H2B--miRFP670-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Track cell-cycle progression and continuous mitotic chromatin dynamics using the 3-color FUCCI2 + H2B-miRFP670 reporter. G1-phase cells express mCherry-Cdt1 (red), S/G2/M cells express mVenus-Geminin (green), and far-red H2B-miRFP670 labels chromatin continuously across interphase and prophase -> metaphase -> anaphase -> telophase division. Temperature accelerates or slows cell-cycle progression; perfusion can deliver cell-cycle inhibitors (e.g. thymidine S-block, nocodazole M-block).

**Devices:** Temperature — Higher temperature accelerates cell-cycle progression | Perfusion — Delivers cell-cycle inhibitors (e.g. thymidine block, nocodazole)

**Parameters:** `n_cells` (Initial cell count (default 60)) · `g1_duration` (G1 phase duration in steps (default 30)) · `s_duration` (S phase duration in steps (default 15))

## gel_doc

*Electrophoresis gel (western, DNA agarose, or Coomassie) — Gel documentation (transillumination / chemiluminescence)*

Simulates a gel electrophoresis documentation system for western, DNA agarose, or Coomassie SDS-PAGE gels. Renders photorealistic multi-lane band patterns with configurable lane count and gel type.

<p style="display:flex;gap:4px"><img src="gallery/frames/gel_doc_01.png" width="24%"> <img src="gallery/frames/gel_doc_02.png" width="24%"> <img src="gallery/frames/gel_doc_03.png" width="24%"> <img src="gallery/frames/gel_doc_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![gel-image](https://img.shields.io/badge/gel--image-ADD3FF)

**Experiment guide:** A gel electrophoresis documentation image. View multi-lane band patterns from western blots, DNA agarose gels, or Coomassie-stained protein gels. Navigate the gel with XY stage, adjust exposure/focus, and zoom with objectives. Useful for training lane-detection and band-quantification pipelines.

**Parameters:** `n_lanes` (Number of gel lanes (default 8)) · `gel_type` (Gel type: 'western', 'dna'/'agarose', or 'coomassie' (default 'western'))

## histology

*H&E-stained tissue section — Brightfield histopathology (RGB output)*

Simulates H&E-stained histology tissue sections with configurable tissue type and tumour grade. Supports separate hematoxylin and eosin pseudo-channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/histology_01.png" width="24%"> <img src="gallery/frames/histology_02.png" width="24%"> <img src="gallery/frames/histology_03.png" width="24%"> <img src="gallery/frames/histology_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![H-and-E](https://img.shields.io/badge/H--and--E-ADD3FF) ![hematoxylin](https://img.shields.io/badge/hematoxylin-ADD3FF) ![eosin](https://img.shields.io/badge/eosin-ADD3FF)

**Experiment guide:** A static stained tissue section. Switch between composite H&E view, isolated hematoxylin (nuclei), and eosin (cytoplasm/stroma) channels. Navigate across the slide with XY stage and zoom with objectives. Useful for training histopathology image analysis pipelines.

**Parameters:** `tissue_type` (Tissue morphology preset (default 'glandular')) · `grade` (Tumour differentiation grade (default 0 = normal)) · `n_nuclei` (Number of nuclei to generate (default 200))

## lipid_droplet

*Hepatocytes with intracellular lipid droplets — Phase-contrast + epifluorescence*

Simulates intracellular lipid droplets stained with BODIPY for hepatic steatosis studies. Features steatotic and normal cell populations with temperature and perfusion.

<p style="display:flex;gap:4px"><img src="gallery/frames/lipid_droplet_01.png" width="24%"> <img src="gallery/frames/lipid_droplet_02.png" width="24%"> <img src="gallery/frames/lipid_droplet_03.png" width="24%"> <img src="gallery/frames/lipid_droplet_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![bodipy-channel](https://img.shields.io/badge/bodipy--channel-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe intracellular lipid droplets stained with BODIPY in a hepatocyte monolayer. A configurable fraction of cells are steatotic (fatty) with abundant large droplets. Track lipid accumulation over time. Temperature affects metabolic rate; perfusion delivers lipogenic or lipolytic drugs.

**Devices:** Temperature — Higher temperature increases lipid metabolism rate | Perfusion — Delivers oleic acid (lipogenic) or forskolin (lipolytic) to modulate steatosis

**Parameters:** `n_cells` (Number of hepatocytes (default 25)) · `steatotic_fraction` (Fraction of steatotic cells (default 0.4))

## microfluidics

*Cells in a microfluidic channel — Phase-contrast + epifluorescence*

Simulates cells flowing through a microfluidic channel with optional traps and chemical gradients. Supports temperature and perfusion control.

<p style="display:flex;gap:4px"><img src="gallery/frames/microfluidics_01.png" width="24%"> <img src="gallery/frames/microfluidics_02.png" width="24%"> <img src="gallery/frames/microfluidics_03.png" width="24%"> <img src="gallery/frames/microfluidics_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![fluorescein](https://img.shields.io/badge/fluorescein-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Watch cells flowing through a microfluidic channel with optional trapping posts and chemical gradients. Use perfusion to control flow speed and deliver fluorescein for gradient visualisation. Temperature affects cell viability and motility. Useful for studying shear stress effects and chemotaxis in confined geometries.

**Devices:** Temperature — Affects cell viability and motility in the channel | Perfusion — Controls flow speed and delivers chemical gradients

**Parameters:** `n_cells` (Number of cells in the channel (default 30)) · `channel_width` (Channel width in pixels (default 100)) · `flow_speed` (Flow speed in px/step (default 3.0)) · `n_traps` (Number of trapping posts (default 0))

## mito

*Cultured cells with MitoTracker-stained mitochondria — Brightfield + epifluorescence*

Simulates mitochondrial networks with tubules undergoing fission and fusion. Features MitoTracker staining with configurable fragmentation dynamics.

<p style="display:flex;gap:4px"><img src="gallery/frames/mito_01.png" width="24%"> <img src="gallery/frames/mito_02.png" width="24%"> <img src="gallery/frames/mito_03.png" width="24%"> <img src="gallery/frames/mito_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![MitoTracker](https://img.shields.io/badge/MitoTracker-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe mitochondrial networks stained with MitoTracker. Tubules undergo stochastic fission and fusion, dynamically remodelling the network. Increase fragmentation to simulate stress or drug treatment (e.g. CCCP). Track network topology changes over time for morphometric analysis.

**Parameters:** `n_tubules` (Initial number of mitochondrial tubules (default 80)) · `fragmentation` (Baseline fragmentation level 0–1 (default 0.0)) · `fission_rate` (Fission event probability per step (default 0.03)) · `fusion_rate` (Fusion event probability per step (default 0.03))

## neuron

*Primary cortical neurons in culture — Phase-contrast + epifluorescence*

Simulates cultured neurons with branching dendrites and axons. Features MAP2-GFP and synaptophysin markers for neuronal morphology.

<p style="display:flex;gap:4px"><img src="gallery/frames/neuron_01.png" width="24%"> <img src="gallery/frames/neuron_02.png" width="24%"> <img src="gallery/frames/neuron_03.png" width="24%"> <img src="gallery/frames/neuron_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![MAP2-GFP](https://img.shields.io/badge/MAP2--GFP-ADD3FF) ![synaptophysin](https://img.shields.io/badge/synaptophysin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Observe cultured neurons with branching dendrites and axons. MAP2-GFP labels dendrites; synaptophysin marks presynaptic terminals. Track neurite outgrowth and synapse formation over time. Useful for training neurite-tracing and synapse-detection algorithms.

**Parameters:** `n_neurons` (Number of neurons (default 8)) · `world_size` (World size in pixels (default 512))

## optogenetic

*Polarized migrating fibroblasts with PA-Rac1 optogenetic actuator — Phase-contrast + epifluorescence*

Simulates polarized migrating fibroblasts with optogenetic PA-Rac1-like SLM stimulation driving directional protrusion, re-polarization, and crawling migration with tethered rear-tail retraction.

<p style="display:flex;gap:4px"><img src="gallery/frames/optogenetic_01.png" width="24%"> <img src="gallery/frames/optogenetic_02.png" width="24%"> <img src="gallery/frames/optogenetic_03.png" width="24%"> <img src="gallery/frames/optogenetic_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF)

**Experiment guide:** Adherent fibroblasts exhibit front-rear polarity with broad ruffling lamellipodia, ovoid nuclei with nucleoli, perinuclear granules, and contractile trailing tails. Draw SLM illumination masks to locally activate Rac1 protrusion, steer cell polarity, and induce directed crawling migration.

**Devices:** SLM — Locally activates PA-Rac1 protrusion in illuminated cell margins, steering polarity and crawling motility

**Parameters:** `n_cells` (Number of cells (default 30)) · `world_size` (World size in pixels (default 600)) · `base_radius` (Base cell soma scale in pixels (default 20))

## organoid

*Intestinal organoid cross-section — Brightfield + epifluorescence*

Simulates a 3D organoid cross-section with lumen, wall cells, and optional budding. Features E-cadherin junctional staining and DAPI nuclear label.

<p style="display:flex;gap:4px"><img src="gallery/frames/organoid_01.png" width="24%"> <img src="gallery/frames/organoid_02.png" width="24%"> <img src="gallery/frames/organoid_03.png" width="24%"> <img src="gallery/frames/organoid_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![E-cadherin](https://img.shields.io/badge/E--cadherin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** View a cross-section through a 3D organoid with a central lumen, polarised wall cells, and optional budding crypts. E-cadherin highlights cell–cell junctions; DAPI labels nuclei. Track organoid growth and morphogenesis over time. Useful for training organoid segmentation and morphometric analysis pipelines.

**Parameters:** `outer_radius` (Organoid outer radius in pixels (default 120)) · `n_cells` (Number of cells in the organoid wall (default 400)) · `n_buds` (Number of crypt buds (default 0))

## plant_cell

*Plant tissue (e.g. onion epidermis, Elodea leaf) — Brightfield (iodine) + epifluorescence*

Simulates rectangular plant cells with cell walls, chloroplasts, and vacuoles. Features iodine staining with DAPI and Calcofluor-White channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/plant_cell_01.png" width="24%"> <img src="gallery/frames/plant_cell_02.png" width="24%"> <img src="gallery/frames/plant_cell_03.png" width="24%"> <img src="gallery/frames/plant_cell_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![iodine-stain](https://img.shields.io/badge/iodine--stain-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![Calcofluor-White](https://img.shields.io/badge/Calcofluor--White-ADD3FF)

**Experiment guide:** View rectangular plant cells with rigid cell walls, chloroplasts, and central vacuoles. Iodine staining highlights starch granules; Calcofluor-White labels cell walls; DAPI labels nuclei. Useful for teaching plant cell anatomy and training cell-wall segmentation algorithms.

**Parameters:** `world_size` (World size in pixels (default 512)) · `cell_length_range` (Cell length range in px (default (150, 250))) · `wall_thickness` (Cell wall thickness in px (default 7.0))

## plate_reader

*96-well microplate (absorbance / fluorescence) — Plate reader heatmap*

Simulates a microplate reader producing well-based absorbance or fluorescence heatmaps. Channels vary by assay preset (viability, ELISA, Bradford, etc.).

<p style="display:flex;gap:4px"><img src="gallery/frames/plate_reader_01.png" width="24%"> <img src="gallery/frames/plate_reader_02.png" width="24%"> <img src="gallery/frames/plate_reader_03.png" width="24%"> <img src="gallery/frames/plate_reader_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![primary](https://img.shields.io/badge/primary-ADD3FF) ![reference](https://img.shields.io/badge/reference-ADD3FF) ![Channel](https://img.shields.io/badge/Channel-DBC8FF)

**Experiment guide:** Simulates a microplate reader producing well-based absorbance or fluorescence readings displayed as a heatmap. Choose from assay presets (viability, ELISA, Bradford, kinase, etc.) that set appropriate wavelengths and dose–response curves. Useful for training plate-layout analysis and hit-calling pipelines.

**Parameters:** `assay_type` (Assay preset: 'viability', 'elisa', 'bradford', etc. (default 'viability'))

## pollen_tube

*Germinating pollen tubes (in vitro tip-growth assay) — Brightfield + GCaMP-like tip Ca2+ fluorescence*

8-15 germinating pollen tubes growing from grains at the left edge of the FOV.  Each tube extends along its heading at an oscillatory rate (period ~25 steps, amplitude +/-55%); tip [Ca2+] oscillates at the same period and leads growth by ~90 deg.  Latrunculin-B (Perfusion=Drug) stalls growth; BAPTA-AM (Perfusion=Drug_B) flattens the Ca2+ oscillation and dims the tip gradient.

<p style="display:flex;gap:4px"><img src="gallery/frames/pollen_tube_01.png" width="24%"> <img src="gallery/frames/pollen_tube_02.png" width="24%"> <img src="gallery/frames/pollen_tube_03.png" width="24%"> <img src="gallery/frames/pollen_tube_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![calcium](https://img.shields.io/badge/calcium-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Acquire a 30-100 frame timelapse at 10x or 20x.  Detect tip positions per frame (calcium channel — bright Gaussian at tip — is the clean readout); link nearest-neighbour to track each tube. Per-tube quantities of interest:
  - extension rate dL/dt (px/step)
  - oscillation period (autocorrelation of dL/dt or tip-Ca peak)
  - tip Ca2+ peak vs shaft baseline (gradient strength)
  - drug response: % growth-rate reduction under Perfusion=Drug,     oscillation suppression under Perfusion=Drug_B.

**Devices:** Perfusion — Drug (latrunculin-B): tip extension scales to 0.05x base rate (near-stall); Drug_B (BAPTA-AM): tip Ca2+ gradient flattens (oscillation amp -> 0, peak -> 0.35x); Off/Slow/Medium/Fast/Wash: drug cleared / not active.

**Parameters:** `n_tubes` (Number of pollen tubes (default 10)) · `base_growth_rate_px` (Mean tip extension per step in world px (default 1.4)) · `oscillation_period_steps` (Cycle period (default 25)) · `oscillation_amplitude` (+/- fraction of base rate (default 0.55)) · `tube_width_px` (Tube diameter in world px (default 7.5)) · `ca_decay_length_px` (Tip-gradient e-folding distance (default 12)) · `ca_phase_lead` (Tip-Ca leads growth by this radians (default pi/2)) · `seed` (RNG seed)

## reaction_diffusion

*Gray–Scott reaction–diffusion system — Pseudo-fluorescence (activator / inhibitor concentration maps)*

Simulates Gray-Scott reaction-diffusion Turing patterns with activator and inhibitor species. Supports SLM-based perturbation with configurable F/K parameters.

<p style="display:flex;gap:4px"><img src="gallery/frames/reaction_diffusion_01.png" width="24%"> <img src="gallery/frames/reaction_diffusion_02.png" width="24%"> <img src="gallery/frames/reaction_diffusion_03.png" width="24%"> <img src="gallery/frames/reaction_diffusion_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![both-species](https://img.shields.io/badge/both--species-ADD3FF) ![activator-U](https://img.shields.io/badge/activator--U-ADD3FF) ![inhibitor-V](https://img.shields.io/badge/inhibitor--V-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![SLM-Mode](https://img.shields.io/badge/SLM--Mode-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Watch Turing patterns emerge from a Gray–Scott reaction–diffusion system. The activator (U) and inhibitor (V) form spots, stripes, or waves depending on feed/kill parameters (F, K). Use SLM masks to locally perturb concentrations and seed new pattern domains. SLM-Mode toggles between adding activator and adding inhibitor.

**Devices:** SLM — Locally perturbs species concentrations in illuminated regions | SLM-Mode — Toggles perturbation target between activator (U) and inhibitor (V)

**Parameters:** `grid_size` (Simulation grid size in pixels (default 512)) · `preset` (Pattern preset: 'waves', 'spots', 'stripes', etc. (default 'waves')) · `F` (Feed rate (default depends on preset)) · `K` (Kill rate (default depends on preset))

## sperm

*Motile mammalian sperm (CASA wet-mount preparation) — Phase-contrast brightfield + epifluorescence (DAPI chromatin)*

Motile mammalian spermatozoa (~30 per FOV) in a wet-mount CASA phase-contrast + DAPI chamber. Pyriform heads with phase halos, acrosomal/post-acrosomal contrast, and 3D tumbling; tapered midpiece-to-end-piece flagella beating at ~6 Hz; progressive curvilinear motility (30-60 µm/s) for WHO VSL/VAP/VCL/LIN/WOB.

<p style="display:flex;gap:4px"><img src="gallery/frames/sperm_01.png" width="24%"> <img src="gallery/frames/sperm_02.png" width="24%"> <img src="gallery/frames/sperm_03.png" width="24%"> <img src="gallery/frames/sperm_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF)

**Experiment guide:** Acquire a 30-100 frame timelapse at 10× or 20×, ~100ms per frame. Detect head centroids per frame, link nearest-neighbor across frames, compute per-track:
  - VSL = displacement(start→end) / total time
  - VCL = sum of step distances / total time
  - VAP = sum of smoothed-path step distances / total time
  - LIN = VSL / VCL  (1.0 = perfectly straight)
  - WOB = VAP / VCL  (close to 1.0 = smooth path)
Per WHO 6th ed thresholds: progressively-motile sperm have VSL > 25 µm/s and LIN > 0.5.

**Parameters:** `n_sperm` (Number of sperm cells (default 30)) · `head_length_px` (Head major axis in world px (default 6)) · `head_width_px` (Head minor axis in world px (default 3)) · `tail_length_px` (Flagellar tail length in world px (default 30)) · `beat_frequency_hz` (Flagellar beat rate (default 6 Hz)) · `forward_speed_range_px` (Per-cell forward velocity range in world px / step (default 3–6)) · `head_wobble_rad` (Per-step heading jitter (default 0.15 rad)) · `seed` (RNG seed)

## spheroid

*Multicellular tumour spheroid (MTS) — Brightfield + epifluorescence*

Simulates a multicellular tumour spheroid cross-section with necrotic core and quiescent rim. Features Calcein-AM (live) and propidium-iodide (dead) viability staining.

<p style="display:flex;gap:4px"><img src="gallery/frames/spheroid_01.png" width="24%"> <img src="gallery/frames/spheroid_02.png" width="24%"> <img src="gallery/frames/spheroid_03.png" width="24%"> <img src="gallery/frames/spheroid_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![Calcein-AM](https://img.shields.io/badge/Calcein--AM-ADD3FF) ![propidium-iodide](https://img.shields.io/badge/propidium--iodide-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** View a cross-section of a multicellular tumour spheroid with a necrotic core, quiescent rim, and proliferating outer shell. Calcein-AM labels live cells green; propidium iodide labels dead cells red. Track spheroid growth and viability gradients over time. Useful for training spheroid segmentation and viability analysis.

**Parameters:** `radius` (Spheroid radius in pixels (default 80)) · `n_cells` (Total number of cells (default 2000)) · `necrotic_fraction` (Fraction of necrotic core (default 0.45))

## spt

*Fluorescent nanoparticles / single molecules — Widefield + TIRF epifluorescence*

Simulates single-particle tracking with free, confined, and directed diffusion modes. Features blinking, bleaching, and widefield/TIRF illumination.

<p style="display:flex;gap:4px"><img src="gallery/frames/spt_01.png" width="24%"> <img src="gallery/frames/spt_02.png" width="24%"> <img src="gallery/frames/spt_03.png" width="24%"> <img src="gallery/frames/spt_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![widefield](https://img.shields.io/badge/widefield-ADD3FF) ![TIRF](https://img.shields.io/badge/TIRF-ADD3FF) ![Illumination](https://img.shields.io/badge/Illumination-DBC8FF)

**Experiment guide:** Track single fluorescent particles undergoing free diffusion, confined diffusion, or directed transport. Particles exhibit stochastic blinking and irreversible photobleaching. Compare widefield vs. TIRF illumination for signal-to-noise. Useful for benchmarking single-particle tracking algorithms.

**Devices:** Illumination — Switches optical path between Widefield epifluorescence and evanescent-wave TIRF

**Parameters:** `n_free` (Free-diffusion particles (default 20)) · `n_confined` (Confined-diffusion particles (default 10)) · `n_directed` (Directed-transport particles (default 5)) · `D_free` (Free diffusion coefficient (default 0.1))

## stress_granule

*Epithelial cells with G3BP1-GFP stress granule reporter — Phase-contrast + epifluorescence*

Simulates stress granule formation and dissolution with G3BP1-GFP foci. Supports SLM stimulation, temperature, and perfusion for stress induction.

<p style="display:flex;gap:4px"><img src="gallery/frames/stress_granule_01.png" width="24%"> <img src="gallery/frames/stress_granule_02.png" width="24%"> <img src="gallery/frames/stress_granule_03.png" width="24%"> <img src="gallery/frames/stress_granule_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![granule-channel](https://img.shields.io/badge/granule--channel-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Watch stress granule formation and dissolution in response to cellular stress. G3BP1-GFP foci appear under heat shock, oxidative stress, or SLM-triggered optogenetic stress. Track foci count and size over time. Temperature induces heat-shock stress; perfusion delivers arsenite or other stressors.

**Devices:** SLM — Triggers localised stress response in illuminated cells, inducing granule formation | Temperature — Heat shock (≥43°C) induces rapid stress granule assembly | Perfusion — Delivers chemical stressors (arsenite, thapsigargin) that trigger granule formation

**Parameters:** `n_cells` (Number of cells (default 30)) · `formation_rate` (Stress granule formation rate (default 0.35)) · `dissolution_rate` (Stress granule dissolution rate (default 0.08)) · `max_foci_per_cell` (Saturation cap (default 25; literature 5-30 SG/cell))

## viability

*Epithelial cells with live/dead viability staining — Phase-contrast + epifluorescence*

Simulates live/dead viability staining with Calcein-AM and Ethidium homodimer-1. Features configurable live fraction with temperature and perfusion.

<p style="display:flex;gap:4px"><img src="gallery/frames/viability_01.png" width="24%"> <img src="gallery/frames/viability_02.png" width="24%"> <img src="gallery/frames/viability_03.png" width="24%"> <img src="gallery/frames/viability_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![calcein-channel](https://img.shields.io/badge/calcein--channel-ADD3FF) ![pi-channel](https://img.shields.io/badge/pi--channel-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Assess cell viability using Calcein-AM (live, green) and Ethidium homodimer-1 (dead, red) dual staining. A configurable fraction of cells are dead at baseline. Temperature and perfusion can modulate viability over time. Useful for training live/dead classification and cytotoxicity quantification pipelines.

**Devices:** Temperature — Extreme temperatures (≥45°C) induce cell death over time | Perfusion — Delivers cytotoxic agents that reduce viability

**Parameters:** `n_cells` (Number of cells (default 60)) · `live_fraction` (Initial fraction of live cells (default 0.85))

## volvox

*Volvox carteri (colonial green alga) — Brightfield / DIC + epifluorescence*

Simulates a swimming Volvox carteri colony with 3D spherical somatic cells and internal daughter colonies (gonidia). Features SLM phototaxis control with chlorophyll autofluorescence and pherophorin ECM honeycomb channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/volvox_01.png" width="24%"> <img src="gallery/frames/volvox_02.png" width="24%"> <img src="gallery/frames/volvox_03.png" width="24%"> <img src="gallery/frames/volvox_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![chlorophyll](https://img.shields.io/badge/chlorophyll-ADD3FF) ![pherophorin](https://img.shields.io/badge/pherophorin-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Watch a Volvox carteri colony swim and roll in 3D. Somatic cells on the surface beat flagella for locomotion; large internal gonidia / daughter colonies sit suspended at distinct 3D Z depths inside the translucent gelatinous sphere. Chlorophyll autofluorescence labels cup-shaped chloroplasts and dense daughter colonies; pherophorin marks the extracellular matrix boundary shell and honeycomb compartment lattice. SLM phototaxis steers the colony toward light.

**Devices:** SLM — Directional light cue that steers phototactic swimming toward illuminated region | Temperature — Affects flagellar beat frequency and swimming speed

**Parameters:** `n_somatic` (Number of somatic cells (default 300)) · `n_gonidia` (Number of internal daughter colonies / gonidia (default 6)) · `colony_radius` (Colony radius in pixels (default 60)) · `swim_speed` (Swimming speed in px/step (default 3.0))

## voronoi

*Epithelial tissue monolayer (static) — Phase-contrast + epifluorescence*

Simulates a static Voronoi tessellation of an epithelial tissue monolayer. Provides phase-contrast, DAPI nuclear, and membrane channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/voronoi_01.png" width="24%"> <img src="gallery/frames/voronoi_02.png" width="24%"> <img src="gallery/frames/voronoi_03.png" width="24%"> <img src="gallery/frames/voronoi_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![OffAxisLED](https://img.shields.io/badge/OffAxisLED-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![STEDDepletion](https://img.shields.io/badge/STEDDepletion-DBC8FF)

**Experiment guide:** A static Voronoi tessellation representing an epithelial monolayer. Navigate the tissue with XY stage and zoom with objectives. Phase-contrast shows cell boundaries, DAPI labels nuclei, and membrane channel highlights cell–cell junctions. Useful as a simple baseline for segmentation benchmarks.

**Parameters:** `n_cells` (Number of cells in the tessellation (default 60)) · `jitter` (Voronoi jitter (randomness) 0–1 (default 0.7)) · `nucleus_fraction` (Nucleus-to-cell area ratio (default 0.3))

## wound_healing

*Epithelial monolayer (scratch-wound assay) — Phase-contrast + epifluorescence*

Simulates a scratch-wound healing assay with migrating epithelial cells. Supports SLM, temperature, perfusion, and electrode for wound closure studies.

<p style="display:flex;gap:4px"><img src="gallery/frames/wound_healing_01.png" width="24%"> <img src="gallery/frames/wound_healing_02.png" width="24%"> <img src="gallery/frames/wound_healing_03.png" width="24%"> <img src="gallery/frames/wound_healing_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF)

**Experiment guide:** Simulates a classic scratch-wound healing assay. Cells are seeded as a confluent monolayer, then a vertical scratch wound is created. Track wound closure over time with phase-contrast time-lapse. Use the Electrode device to apply an electric field for galvanotaxis. Temperature and perfusion control cell migration speed.

**Devices:** SLM — Optogenetic stimulation increases migration speed of illuminated cells | Temperature — Higher temperature increases migration speed | Perfusion — Drug mode can inhibit migration | Electrode — Applies directional electric field for galvanotaxis — cells migrate toward cathode

**Parameters:** `n_cells` (Cell count (default 100)) · `wound_width` (Scratch width in pixels (default 120)) · `migration_speed` (Base migration speed (default 2.0))

## yeast

*Saccharomyces cerevisiae (budding yeast) — Phase-contrast + epifluorescence*

Simulates budding yeast (S. cerevisiae) with cell-wall Calcofluor-White staining and GFP reporter. Supports temperature control and configurable division time.

<p style="display:flex;gap:4px"><img src="gallery/frames/yeast_01.png" width="24%"> <img src="gallery/frames/yeast_02.png" width="24%"> <img src="gallery/frames/yeast_03.png" width="24%"> <img src="gallery/frames/yeast_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![Calcofluor-White](https://img.shields.io/badge/Calcofluor--White-ADD3FF) ![GFP-reporter](https://img.shields.io/badge/GFP--reporter-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![OffAxisLED](https://img.shields.io/badge/OffAxisLED-DBC8FF)

**Experiment guide:** Observe budding yeast cells with Calcofluor-White cell-wall staining and a GFP reporter. Cells divide by budding at a configurable rate. Temperature affects growth rate — optimal at 30°C, arrested below 4°C or above 42°C. Useful for training budding-index and colony-counting algorithms.

**Devices:** Temperature — Growth rate is temperature-dependent; optimal at 30°C, lethal above 42°C

**Parameters:** `n_cells` (Initial cell count (default 200)) · `world_size` (World size in pixels (default 512)) · `division_time` (Mean division time in steps (default 15.0))

## zebrafish

*Zebrafish embryo (Danio rerio, 48 hpf) — Brightfield + epifluorescence*

Simulates a zebrafish embryo tail with beating heart and circulating RBCs. Features flk1-GFP vasculature and myl7-mCherry cardiac marker with temperature and anesthesia.

<p style="display:flex;gap:4px"><img src="gallery/frames/zebrafish_01.png" width="24%"> <img src="gallery/frames/zebrafish_02.png" width="24%"> <img src="gallery/frames/zebrafish_03.png" width="24%"> <img src="gallery/frames/zebrafish_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![flk1-GFP](https://img.shields.io/badge/flk1--GFP-ADD3FF) ![myl7-mCherry](https://img.shields.io/badge/myl7--mCherry-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Anesthesia](https://img.shields.io/badge/Anesthesia-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Observe a zebrafish embryo tail region with a beating heart and circulating red blood cells. flk1-GFP labels vasculature endothelium; myl7-mCherry marks cardiac muscle. Temperature affects heart rate and development speed. Anesthesia (tricaine) slows or stops the heartbeat for stable imaging.

**Devices:** Temperature — Heart rate and development speed scale with temperature; optimal at 28°C | Anesthesia — Tricaine (MS-222) progressively slows heartbeat and suppresses movement

**Parameters:** `n_rbc` (Number of circulating red blood cells (default 30)) · `cardiac_freq` (Cardiac beating frequency in Hz (default 2.5))
