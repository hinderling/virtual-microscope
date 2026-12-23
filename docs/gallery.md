# Virtual Microscope — Backend Gallery

Showcase images and short descriptions for **32** backends. Run `python scripts/generate_movies.py` locally to render showcase MP4 movies.

Dynamics: ![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![static](https://img.shields.io/badge/static-CBCBCC)
Available imaging channels: ![channel](https://img.shields.io/badge/channel-ADD3FF)
Extra hardware devices: ![device](https://img.shields.io/badge/device-DBC8FF)

---

## bacteria

*E. coli (rod-shaped bacteria in microfluidic chemostat) — Phase-contrast + epifluorescence*

E. coli in a shallow flow chamber: microcolonies grow on the glass while swimmers run and tumble at all heights above them. Every cell is an elastic rod that elongates, pinches a septum and splits; neighbours push, bend and line each other up, and crowded colonies buckle into a second layer. Swimmers land and found new colonies, others let go and leave with the medium, now and then a cell bursts and leaves an empty ghost, so the culture keeps dividing indefinitely. Phase contrast and fluorescence are computed with wave optics from one 3D sample: halos, defocus rings and floating debris follow the focus. Supports SLM stimulation / phototaxis, antibiotic disks and Temperature control.

<p style="display:flex;gap:4px"><img src="gallery/frames/bacteria_01.png" width="24%"> <img src="gallery/frames/bacteria_02.png" width="24%"> <img src="gallery/frames/bacteria_03.png" width="24%"> <img src="gallery/frames/bacteria_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![GFP](https://img.shields.io/badge/GFP-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF)

**Experiment guide:** Run long timelapses in steady state: at 37°C the culture doubles about every 20 s, at the 20°C it starts with every minute. Use phase-contrast (mode 0) for rod shape, septa and ghosts, GFP (mode 1) for the uneven expression of a cytoplasmic reporter (easiest to segment), and DAPI (mode 2) to watch nucleoids separate before division. Turn the focus to find swimmers above the glass. Apply SLM masks for localized attractant injection or phototaxis. Vary Temperature: 4°C stops division but not growth, so cells become long bent filaments that are cut back to normal length after rewarming; 42°C slows everything down.

**Devices:** SLM — Injects localized chemoattractant in illuminated ROI (or reduces motility speed under phototaxis mode), enabling closed-loop optogenetic trapping and patterning. | Temperature — Q10 = 2.0 growth scaling centered at 37°C optimal division; <=8°C (incl. 4°C) arrests division and induces curved cold filamentation; >=42°C triggers heat-shock slowdown.

**Parameters:** `n_cells` (Initial cell count (default 200)) · `attached_fraction` (Share of cells that start in colonies on the glass, the rest swims (default 0.5)) · `world_size` (World size in µm (default 512)) · `chemostat_mode` (Open-boundary microfluidic washout steady state (default True))

## blood_smear

*Peripheral blood smear (Wright-Giemsa stain) — Brightfield histology (RGB output)*

Stained peripheral blood smear with soft red cells that press against each other, white cells with lobed or folded nuclei, platelets, stain grains and drying artefacts. The slide is endless: thick end to the left, feather edge to the right. Supports abnormal morphologies and rouleaux.

<p style="display:flex;gap:4px"><img src="gallery/frames/blood_smear_01.png" width="24%"> <img src="gallery/frames/blood_smear_02.png" width="24%"> <img src="gallery/frames/blood_smear_03.png" width="24%"> <img src="gallery/frames/blood_smear_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![wright-giemsa](https://img.shields.io/badge/wright--giemsa-ADD3FF) ![nuclei-aid](https://img.shields.io/badge/nuclei--aid-ADD3FF) ![membrane-aid](https://img.shields.io/badge/membrane--aid-ADD3FF)

**Experiment guide:** A fixed, stained peripheral blood smear. Scan at 10x for the monolayer where red cells just touch, switch to 100x and count a white-cell differential (neutrophils, lymphocytes, monocytes, eosinophils, rare basophils). Drive left into the thick end with its stacked red cells, or right to the feather edge, where cells dry flat and large white cells collect. Focus up and down: cell edges flip between bright and dark, and stain grains come into focus above the cells. The nuclei-aid and membrane-aid channels are easy targets for a first segmentation; sim.get_label_image() and sim.get_visible_cells() give the matching ground truth for the current view, sim.get_ground_truth() the counts of the start field at 10x.

**Parameters:** `n_rbc` (Red blood cells in the start field (default 1150)) · `n_wbc` (White blood cells in the start field (default 15)) · `abnormal_rbc` (Dict of abnormality fractions (sickle, target, spherocyte, elliptocyte, schistocyte, polychromatic, howell_jolly, basophilic_stippling, echinocyte, teardrop, stomatocyte)) · `rouleaux_fraction` (Fraction of RBCs in rouleaux stacks (default 0.0))

## cardio

*iPSC-derived cardiomyocytes — Phase-contrast + epifluorescence*

Confluent human iPSC-derived cardiomyocyte culture, beating in real time: every cell is its own excitable unit, coupled to the neighbours it actually touches, so waves start at a pacemaker cell and spread across the dish cell by cell. Each myocyte pulls along its own axis and the whole elastic sheet deforms, dragging quiet neighbours, stromal cells and debris with it. GCaMP6f calcium, Cx43-mScarlet3 gap junctions and true Zernike phase contrast, with optical pacing, Q10 temperature and perfusion.

<p style="display:flex;gap:4px"><img src="gallery/frames/cardio_01.png" width="24%"> <img src="gallery/frames/cardio_02.png" width="24%"> <img src="gallery/frames/cardio_03.png" width="24%"> <img src="gallery/frames/cardio_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![GCaMP](https://img.shields.io/badge/GCaMP-ADD3FF) ![cell-junctions](https://img.shields.io/badge/cell--junctions-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Time runs in seconds: at the default 1 Hz the layer beats once a second and a wave needs about a quarter of a second to cross the 10x field. Phase-contrast (and DIC/Brightfield/Darkfield on a modular rig) shows myofibril bundles with Z-line striation that shortens in systole -- plain at 40x in the better-differentiated cells, absent in the immature ones -- oval and binucleate nuclei with nucleoli, wide flat stromal cells that the myocytes grow over, gaps in the layer, and dead cells and debris that ride along with every beat. GCaMP6f shows the wave arrive cell by cell with a fast rise and a slow decay, spontaneous local release in leaky cells between beats, and the odd ectopic run; cell-junctions resolves the Cx43 plaques that carry it. Watch for beat-to-beat variation and for a quiet cell that stays dark. Use SLM to pace optically (lit myocytes fire at 1.7 Hz and capture the dish), Perfusion for isoproterenol (Drug: faster, stronger), blebbistatin (Drug_B: the twitch stops while calcium keeps cycling), verapamil, lidocaine (slower conduction) or caffeine, with reversible Wash/Off and Fix; Temperature for Q10 ≈ 2 chronotropy (the medium takes a few seconds to follow); ZStage to focus through the layer.

**Devices:** SLM — Lit myocytes become a 1.7 Hz pacemaker and launch waves that capture the dish | Temperature — Beat rate and kinetics follow the set temperature (Q10 ≈ 2 around 37°C), with a few seconds of lag | Perfusion — Drug: isoproterenol (+50% rate, +inotropy, leakier stores); Drug_B: blebbistatin (the twitch stops, the calcium transient does not); also verapamil, lidocaine and caffeine; Wash/Off: reversible washout; Fix: the layer stops moving over about a second | ZStage — Focus through the layer: substrate-level myofibrils, nuclei, and granules and debris above

**Parameters:** `n_cells` (Number of cells in the dish, myocytes and stroma together (default 300)) · `normal_freq` (Pacemaker rate in Hz, i.e. beats per second (default 1.0)) · `arrhythmia_fraction` (Size of the ectopic focus; 0 disables ectopic firing (default 0.12))

## celegans

*C. elegans (nematode worm) — DIC + epifluorescence*

A corner of a C. elegans plate: adults, larvae and eggs on agar with a bacterial lawn. Worms crawl in their own tracks, back up, make omega turns, bump into and climb over each other, pump, feed and lay eggs; embryos cleave, fold, twitch and hatch. myo-2::GFP marks the pharynx, myo-3::mCherry the body-wall muscle.

<p style="display:flex;gap:4px"><img src="gallery/frames/celegans_01.png" width="24%"> <img src="gallery/frames/celegans_02.png" width="24%"> <img src="gallery/frames/celegans_03.png" width="24%"> <img src="gallery/frames/celegans_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![DIC](https://img.shields.io/badge/DIC-ADD3FF) ![GFP-pharynx](https://img.shields.io/badge/GFP--pharynx-ADD3FF) ![mCherry-body](https://img.shields.io/badge/mCherry--body-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Follow the adult in the middle of the plate with the stage: it leaves the field within seconds. At 10x watch crawling, reversals, omega turns, encounters and the tracks left in the lawn; an egg hatches within the first 20 s. At 40x and 100x focus through the pharynx with its pumping bulbs, the gut granules, the oocytes and the embryos in the uterus. GFP-pharynx gives two bright bulbs per animal that are easy to segment and track, mCherry-body the muscle cells along the body. Perfuse levamisole (short, stiff), aldicarb (the same, slowly) or ivermectin (limp, straight) and compare the paralysis. Animals are drawn at about a quarter of their real size so that a whole adult fits the 10x field.

**Devices:** Temperature — Crawling, pumping and development speed up with warmth and slow down in the cold; above 25 °C heat stress slows the worms again | Perfusion — Drug: levamisole, Drug_B: aldicarb (ivermectin via apply_drug) paralyse the worms, each with its own posture; Wash: gradual recovery; Fix: everything stops

**Parameters:** `worm_length` (Worm body length in pixels (default 250)) · `worm_width` (Worm body width in pixels (default 18)) · `speed` (Crawling speed in px/s (default 40)) · `n_adults` (Adults on the plate (default: by plate size, 6 on 2048 px)) · `n_larvae` (Larvae on the plate (default: by plate size, 9 on 2048 px)) · `n_eggs` (Laid eggs on the plate (default: by plate size, 26 on 2048 px))

## cleavage_furrow

*Living epithelial monolayer with asynchronous mitotic cytokinesis — Nomarski DIC + myosin-mRFP fluorescence*

Confluent, mechanically coupled epithelial monolayer with ~2-5 asynchronous mitoses at all times.  Neighbours creep in when a cell rounds up and are pushed back out when its daughters respread; round cells that meet flatten against each other.  Each division runs through rounding (NEBD, chromosomes congressing one by one, a metaphase plate that rocks, retraction fibres) -> anaphase, with a broad equatorial myosin band that narrows into the contractile ring (~0.30 px/step at 20 deg C, modelling 2-4 um/min per Mabuchi 1994 / Carvalho 2009) and blebbing poles -> abscission (intercellular bridge / Flemming body, cut on one side, remnant kept by one daughter) -> respreading and regrowth of both daughters.  Crowding-induced extrusion (Eisenhoffer 2012) keeps the cell number constant; shed cells bleb, let go and drift off.  Vesicles run along microtubules, mitochondria wriggle, and nuclei, nucleoli and round cells each have their own focus.  Myosin-mRFP shows junctional belts, stress fibres, a bright mitotic cortex, and a contractile ring peaking mid-ingression (Schroeder 1968).

<p style="display:flex;gap:4px"><img src="gallery/frames/cleavage_furrow_01.png" width="24%"> <img src="gallery/frames/cleavage_furrow_02.png" width="24%"> <img src="gallery/frames/cleavage_furrow_03.png" width="24%"> <img src="gallery/frames/cleavage_furrow_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![myosin](https://img.shields.io/badge/myosin-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF)

**Experiment guide:** Event-triggered smart-microscopy cytokinesis workflow:
  1. Monitor the confluent monolayer continuously at low magnification      (10x) in brightfield or low-exposure myosin-mRFP to detect newly      rounding prophase/metaphase cells (strong DIC relief + rising      cortical myosin-mRFP).
  2. Trigger high-magnification (20x/40x) fast timelapse acquisition on      detected mitotic events to track equatorial ring constriction      (dR/dt in px/step), time-to-scission (ring < 10% R_equator),      abscission midbody thinning, and post-mitotic daughter flattening      back into the interphase monolayer.
  3. Pharmacology & temperature perturbations:
     - Perfusion=Drug (blebbistatin): stalls contractile ring ingression        (100% rate suppression) while the chromosomes still part; stress fibres dissolve.
     - Perfusion=Drug_B (Y-27632): reduces ingression rate to 0.5x.
     - Perfusion=Wash: clears drug so stalled rings resume constriction.
     - Temperature: Q10 = 2.3 (ref 20 deg C) scales ingression & mitotic speed.

**Devices:** Perfusion — Drug (blebbistatin, myosin II inhibitor): ingression rate -> 0 (active rings stall, stress fibres and blebs fade, chromosomes still segregate); Drug_B (Y-27632, ROCK inhibitor): ingression rate scaled to 0.5x; Wash: drug cleared and stalled rings resume smooth ingression.  Any flow carries floating debris along. | Temperature — Q10 = 2.3, reference 20 deg C (room temp / device default). T=30 -> 2.3x base rate; T=10 -> 0.43x base rate. Scales mitotic rounding, ring closure, abscission, and daughter flattening.

**Parameters:** `n_cells` (Number of asynchronously cycling mitotic slots in monolayer (default 12)) · `base_ingression_rate_px` (Mean ring-closure rate per step in world px (default 0.30)) · `ingression_rate_jitter` (Per-cell rate spread (default 0.08)) · `ring_initial_fraction` (ring_radius/R_equator at anaphase onset (default 0.95)) · `scission_fraction` (ring_radius/R_equator threshold for abscission (default 0.10)) · `myosin_peak_fraction` (Fraction at which myosin ring signal peaks (default 0.50)) · `q10` (Temperature Q10 on rate (default 2.3)) · `ref_temperature_c` (Reference temperature for Q10 (default 20)) · `continuous` (Run continuous homeostatic monolayer mode (default True)) · `seed` (RNG seed)

## colony_counter

*Bacterial colony plate (agar) — Brightfield plate imaging*

A Petri dish of bacterial colonies photographed from above while it incubates. Colonies creep over the agar, compete for food, flatten against each other and merge; blue-white (lacZ) colour develops later than the colonies. Spread, streak and lawn (disc diffusion) plates, optional GFP.

<p style="display:flex;gap:4px"><img src="gallery/frames/colony_counter_01.png" width="24%"> <img src="gallery/frames/colony_counter_02.png" width="24%"> <img src="gallery/frames/colony_counter_03.png" width="24%"> <img src="gallery/frames/colony_counter_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![plate-image](https://img.shields.io/badge/plate--image-ADD3FF) ![blue-channel](https://img.shields.io/badge/blue--channel-ADD3FF) ![gfp-channel](https://img.shields.io/badge/gfp--channel-ADD3FF) ![Channel](https://img.shields.io/badge/Channel-DBC8FF)

**Experiment guide:** The plate opens after 16 h at 37 C with pinprick colonies; a minute later a day has passed, lonely colonies are big, crowded ones small, and neighbours have met. Count colonies (when is the best time to do it?), separate touching ones, score blue and white (the blue channel makes every pale colony stand out from the yellow agar), or measure growth curves. Look out for satellites around resistant colonies, late pinpricks, and now and then a mould that is not yours to count. Ground truth follows what is visible right now. dynamic=False gives a finished plate; plate_type='lawn' with zone_discs is a Kirby-Bauer test.

**Parameters:** `n_colonies` (Number of colonies (default 200)) · `plate_type` (Plate type: 'spread', 'streak' or 'lawn' (default 'spread')) · `staining` (Optional staining: 'blue-white', 'gfp', or None) · `dynamic` (Keep growing in real time (default True); False = finished plate after 24 h) · `growth_rate` (Speed of the incubation clock (default 0.1, about a quarter of an hour per second)) · `satellite_fraction` (Fraction of colonies with a ring of satellites (default 0.03)) · `zone_discs` (Antibiotic discs: list of {x, y, radius, antibiotic})

## dictyostelium

*Dictyostelium discoideum (social amoeba) — Dark-field / phase-contrast + epifluorescence*

A lawn of starving Dictyostelium discoideum amoebae that aggregates while you watch. Every cell is simulated: it crawls with splitting pseudopods, deforms and climbs over its neighbours, relays cAMP pulses and follows them. Waves, branching head-to-tail streams, rotating mounds and migrating slugs that leave a slime trail emerge from that, and fresh amoebae wander in afterwards. bPAC optogenetics (SLM) and temperature control.

<p style="display:flex;gap:4px"><img src="gallery/frames/dictyostelium_01.png" width="24%"> <img src="gallery/frames/dictyostelium_02.png" width="24%"> <img src="gallery/frames/dictyostelium_03.png" width="24%"> <img src="gallery/frames/dictyostelium_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![dark-field](https://img.shields.io/badge/dark--field-ADD3FF) ![GFP](https://img.shields.io/badge/GFP-ADD3FF) ![cAMP-reporter](https://img.shields.io/badge/cAMP--reporter-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF)

**Experiment guide:** Start at 10x in the cAMP-reporter channel: within seconds, waves of cAMP spread from pacemaker cells, and cells round up briefly as a wave hits them. Switch to dark-field: after about 20 s the amoebae line up head-to-tail in branching streams, after about 40 s they pile up in rotating mounds, and from about 80 s on most mounds grow a tip and stretch into slugs that crawl away, while a few stay where they are. Zoom to 40x on the open lawn to see pseudopods split, contractile vacuoles fill and empty, and vesicles jostle. Things to try: segment and track single cells before they stream (sim.get_label_image() returns the true instance mask of the current view); measure wave speed and period in the cAMP channel; project a spot onto the SLM (core.setSLMImage + core.displaySLMImage) to make the lit cells release cAMP and create an aggregation centre of your own; compare slug size and speed; compare Temperature settings (22°C is optimal); trigger Reset (core.setState('Reset', 1)) for a fresh lawn. Time is strongly compressed: a real aggregation takes 6-10 hours, with a wave every ~6 minutes.

**Devices:** SLM — Optogenetic bPAC stimulation: cells under the mask projected via setSLMImage + displaySLMImage produce and release cAMP. This starts waves at the lit spot and attracts the cells around it; empty agar does not respond | Temperature — Q10=2.0 kinetics around 22°C (10°C cold slowdown, 22°C optimal, >30°C heat suppression); crawling, signalling and development speed up or slow down together, within a few seconds of the change | Reset — One-shot reset (setState('Reset', 1) / 'Trigger'): fresh lawn of single amoebae on clean agar with new pacemakers and no cAMP | SIMPattern — Structured illumination pattern state for optical super-resolution acquisition

**Parameters:** `n_cells` (Number of amoebae in and around the field of view (default 1700)) · `n_pacemakers` (Number of pacemaker cells that start the first waves (default 3)) · `relay_radius` (Reach of the cAMP relay between cells in world pixels (default 40))

## erk_ktr

*Multi-well adherent cells with optoFGFR + ERK-KTR translocation reporter — Phase-contrast + 3-channel epifluorescence + SLM projection*

Simulates a multi-well culture of crawling epithelial-like cells expressing the optoFGFR optogenetic actuator (mVenus), an ERK-KTR nuclear-to-cytosolic translocation biosensor (mScarlet3), and an H2B nuclear marker (miRFP670). Cells form islands with shared, curved borders, divide, die, and pass ERK pulses on to their neighbours. A projected CyanStim SLM light path allows closed-loop feedback control.

<p style="display:flex;gap:4px"><img src="gallery/frames/erk_ktr_01.png" width="24%"> <img src="gallery/frames/erk_ktr_02.png" width="24%"> <img src="gallery/frames/erk_ktr_03.png" width="24%"> <img src="gallery/frames/erk_ktr_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![miRFP](https://img.shields.io/badge/miRFP-ADD3FF) ![mVenus](https://img.shields.io/badge/mVenus-ADD3FF) ![mScarlet](https://img.shields.io/badge/mScarlet-ADD3FF) ![CyanStim](https://img.shields.io/badge/CyanStim-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![NewExperiment](https://img.shields.io/badge/NewExperiment-DBC8FF)

**Experiment guide:** Cells crawl inside rounded-square wells: thin lamellipodia protrude and ruffle, adhesions stay fixed on the substrate, tails stretch, detach and leave retraction fibres. Neighbours press against each other, stick together and part again. Watch for mitoses (rounding up, metaphase plate, furrow, midbody) and apoptoses (blebbing, nuclear fragments, a corpse that floats off): a dying cell sets off a wave of ERK activity in the cells around it. Segment nuclei in miRFP (H2B-miRFP670), read out pathway activity via the cytoplasm-to-nucleus (C/N) ratio of ERK-KTR in mScarlet (bright nuclei when resting, exporting to the cytoplasm after stimulation), inspect optoFGFR expression in mVenus, and deliver spatially patterned blue light pulses through the SLM in the CyanStim channel. Use turnover=0 for a quiet culture without divisions, deaths and spontaneous pulses, sim.lineage and sim.cell_ids as ground truth for tracking, sim.well_positions to visit multiple wells and sim.slm_affine for DMD calibration exercises.

**Devices:** SLM — Delivers patterned blue stimulation light in the CyanStim channel, activating optoFGFR to trigger ERK-KTR nuclear export and directed protrusion/migration | NewExperiment — Resets or recreates the cell population with a fresh deterministic seed

**Parameters:** `n_cells` (Cell density per 10x field of view (default 45)) · `n_wells` (Number of wells or (nx, ny) grid (default 2)) · `well_size` (Side length of each rounded-square well in um (default 2048)) · `base_radius` (Mean cell radius in um (default 20)) · `turnover` (Pace of divisions, deaths and spontaneous ERK pulses (default 1, 0 = none))

## fibroblast

*Live migrating adherent fibroblasts (primary / NIH-3T3) — Nomarski DIC transmitted light + epifluorescence (DAPI, phalloidin)*

Simulates a living culture of fibroblasts from one mechanical model per cell: a contractile membrane pinned to focal adhesions that stay fixed on the glass. A branched actin network grows at the leading edge and pushes it forward, or slides back and folds into ruffles. New adhesions form behind the edge, some mature, stress fibers assemble between them along the direction of travel and dissolve when an anchor is lost, and thin tails stretch, detach and retract. Neighbours slide thin margins over each other but not their bodies. Cells divide (rounding on retraction fibers, metaphase plate, contractile ring, respreading daughters), now and then one dies, blebs and floats off, and newcomers crawl in. Time is compressed. Rendered in Nomarski DIC with DAPI and phalloidin fluorescence, with debris on the glass, out-of-focus floaters and dust on the optics. Actin drugs, temperature and uniaxial stretch act by changing the assembly, turnover and contraction rates.

<p style="display:flex;gap:4px"><img src="gallery/frames/fibroblast_01.png" width="24%"> <img src="gallery/frames/fibroblast_02.png" width="24%"> <img src="gallery/frames/fibroblast_03.png" width="24%"> <img src="gallery/frames/fibroblast_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![phalloidin](https://img.shields.io/badge/phalloidin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Stretch](https://img.shields.io/badge/Stretch-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Watch fibroblasts crawl in Nomarski DIC (brightfield): flat ruffling lamellipodia, granular bodies around the nucleus, concave flanks hung between adhesions, and tails that thin out and let go. Switch to phalloidin and follow single stress fibers: their ends stay on focal adhesions fixed to the glass while the cell moves over them, and fibers fade and are replaced rather than being carried along; after a turn the old set fades while a new one forms along the new course. From 20x up, the bright ragged band at the front is the branched network: it drives the edge forward and thickens where a resting edge starts to move. DAPI shows nuclei with chromatin texture and dark nucleoli at different depths. A cell is always about to divide: follow the chromosomes in DAPI from rosette to plate to two sets, and count mitotic cells. Nocodazole arrests cells in metaphase; without actin or myosin the ring fails and cells become binucleate. Ground truth lists every cell by id, with mother, phase and nuclei. Set Perfusion='Drug' (cytochalasin-D) or 'Drug_B' (latrunculin-A) to dissolve F-actin and pull cells back onto their last adhesions, then 'Wash' or 'Off' to watch them respread; 'Fix' freezes the specimen. From Python, sim.apply_drug('blebbistatin') or 'y27632' dissolves stress fibers and gives branched cells with long tails. Apply Stretch (5%-20%) and measure how fibers reorient perpendicular to the strain by turnover, and compare 37 C with the cold.

**Devices:** Temperature — Scales crawling, ruffling and cytoskeletal turnover; cold (<=10 C) stalls migration and partially depolymerizes F-actin | Perfusion — 'Drug' delivers cytochalasin-D and 'Drug_B' latrunculin-A (stress fibers dissolve, lamellipodia stop, cells shrink back between their last adhesions); 'Wash' or 'Off' lets cells recover; 'Fix' freezes all motion | Stretch — Uniaxial strain (5%-20%) destabilizes adhesions and fibers along the strain axis; new ones assemble perpendicular to it | DeformableMirror — Applies Zernike wavefront aberrations/corrections to the optical PSF | RotationStage — Rotates the specimen field of view | SIMPattern — Applies structured illumination excitation patterns

**Parameters:** `n_cells` (Number of migrating fibroblasts (default 18; they divide, die, leave and arrive)) · `world_size` (World size in pixels (default 512))

## fish

*Fixed adherent epithelial cells hybridised with two-colour smFISH probes — Phase-contrast + high-NA epifluorescence*

Fixed, spread cells hybridised with two smFISH probe sets, rendered in 3-D through a physical widefield PSF: every mRNA is a diffraction-limited spot at its own height that opens into rings when it leaves focus, active genes are the few brighter dots inside the nucleus, and lipofuscin, stuck probe and precipitate are there to be told apart from signal. Expression varies from cells with none to cells with hundreds of transcripts; the count of every cell is known exactly.

<p style="display:flex;gap:4px"><img src="gallery/frames/fish_01.png" width="24%"> <img src="gallery/frames/fish_02.png" width="24%"> <img src="gallery/frames/fish_03.png" width="24%"> <img src="gallery/frames/fish_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![fish-channel](https://img.shields.io/badge/fish--channel-ADD3FF) ![fish-green-channel](https://img.shields.io/badge/fish--green--channel-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Count single mRNAs per cell. Segment nuclei in 'DAPI' and cells in 'membrane', then detect spots in 'fish-channel' (a bursty gene that is amplified in some cells) and 'fish-green-channel' (an evenly expressed housekeeping gene). Focus through the cell at 40x or 100x: one plane shows only part of the molecules, so take a z-stack and project it. Look for 1-10 bright transcription sites in the nucleus and divide their brightness by that of a single mRNA to get the number of nascent transcripts. Mitotic cells are round, have no transcription sites and keep RNA off their chromosomes. Spots seen in both colours are lipofuscin or precipitate: false positives. Set Fluidics='wash' to strip the probes (the no-probe control: what remains is background) and 'probe' to hybridise again. Compare with sim.get_fish_copy_numbers(), sim.get_spots() and sim.get_label_image().

**Devices:** Fluidics — 'wash' strips the FISH probes within ~20 s, 'probe' hybridises them again; 'buffer' and the others leave the slide as it is | Perfusion — 'Wash' and 'Probe' act like the Fluidics positions; drugs and flow do nothing to fixed cells | Modality — 'confocal' and 'lattice_lightsheet' reject out-of-focus light, 'sted_burst' also sharpens the spots | DeformableMirror — Zernike aberrations: spots turn into streaks, crosses and comets | Temperature — No biological effect (fixed specimen); a warm camera is slightly noisier | Electrode — No effect on fixed cells

**Parameters:** `n_cells` (Number of adherent cells in the world (default 40)) · `locus_copies` (Normal gene copy number per nucleus (default 2)) · `amplified_fraction` (Fraction of cells with extra copies of the red gene (default 0.20))

## fucci

*Dense epithelial cancer cell culture with FUCCI2 + H2B-miRFP670 chromatin + SYTOX-Blue dead-cell stain — Phase-contrast + 4-color epifluorescence*

A crowded, living HeLa-like culture with 4-color fluorescence: FUCCI2 cell-cycle reporters (mCherry-Cdt1 red in G1, mVenus-Geminin green in S/G2/M, both in early S), H2B-miRFP670 chromatin and the dead-cell stain SYTOX-Blue. Cells crawl, push, flatten against each other and close the gaps in the sheet; nuclei touch, dent and overlap. Cells round up, line up their chromosomes and divide into two colourless daughters; others bleb, break into fragments and float away. Phase contrast shows the same cells with organelles, nucleoli and halos. In a full dish births and deaths balance for as long as you watch.

<p style="display:flex;gap:4px"><img src="gallery/frames/fucci_01.png" width="24%"> <img src="gallery/frames/fucci_02.png" width="24%"> <img src="gallery/frames/fucci_03.png" width="24%"> <img src="gallery/frames/fucci_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![mCherry-Cdt1](https://img.shields.io/badge/mCherry--Cdt1-ADD3FF) ![mVenus-Geminin](https://img.shields.io/badge/mVenus--Geminin-ADD3FF) ![H2B-miRFP670](https://img.shields.io/badge/H2B--miRFP670-ADD3FF) ![SYTOX-Blue](https://img.shields.io/badge/SYTOX--Blue-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Image continuous proliferation <-> apoptosis homeostasis and cytotoxic pharmacology in a dense epithelial monolayer across 5 channels: phase-contrast (cobblestone sheet with smooth mitotic rounding halos and refractile apoptotic surface blebs), mCherry-Cdt1 (red G1), mVenus-Geminin (green S/G2/M, golden-amber early-S overlap), H2B-miRFP670 (far-red chromatin across interphase, mitosis, and apoptotic pyknosis), and SYTOX-Blue (UV/SCFP2 dead-cell nuclear stain excluded from live cells and bright in permeabilized late-apoptotic pyknotic/fragmented nuclei). At 37°C baseline, ongoing mitotic divisions continuously balance multi-step apoptotic deaths and extrusions. Apply Perfusion='Drug' (state 4, staurosporine) to arrest G1/S entry and trigger a dramatic SYTOX-Blue+ apoptosis surge; Perfusion='Drug_B' (state 5, CDK4/6 inhibitor palbociclib) for cytostatic G1 arrest (mCherry-Cdt1+) without killing cells; Perfusion='Wash'/'Off' to clear drug and dead corpses so surviving cells proliferate back to confluence; Temperature >= 42°C for thermal apoptosis (low temp slows cell cycle); and Reset='Trigger' to restore a fresh monolayer. Query sim.get_fucci_state() for phase counts, n_alive, n_apoptotic, n_sytox_positive, total_divisions, total_apoptoses, and total_extrusions. To grade a segmentation, compare it with sim.get_label_image('nuclei') or ('cells'): the true outline of every cell in the current field of view, labelled with sim.cell_ids; sim.mother_ids gives the lineage.

**Devices:** Temperature — 37°C optimal homeostasis; low temp slows cycle (Q10 ~ 2.0); >= 42°C induces thermal apoptosis | Perfusion — 'Drug' (4) induces staurosporine cytotoxicity & SYTOX-Blue+ apoptosis surge; 'Drug_B' (5) induces cytostatic G1 arrest (CDK4/6i) without killing; 'Wash'/'Off' clears drug for proliferation recovery | Fluidics — 'drug_A' delivers cytotoxic apoptosis inducer after dead-volume delay; 'drug_B' delivers cytostatic G1 inhibitor; 'buffer' washes out | Reset — Triggering Reset puts a fresh dish on the stage

**Parameters:** `n_cells` (Cells at the start (default 340; about 400 fill a 512 um field, fewer start as islands)) · `g1_duration` (G1 phase duration in s for cells with room to grow (default 30)) · `s_duration` (S phase duration in s for cells with room to grow (default 15)) · `g2_duration` (G2 phase duration in s for cells with room to grow (default 10)) · `m_duration` (M phase duration in s (default 8))

## gel_doc

*Electrophoresis gel (monochrome UV/SYBR DNA agarose, Western blot, or Coomassie SDS-PAGE) — Gel documentation (UV transillumination / chemiluminescence / white-light)*

A gel documentation box with a real-looking gel in it. The default is an agarose DNA gel on a UV transilluminator, seen live while it runs: bands leave ragged wells, separate, smile, bow around air bubbles and slowly diffuse, tracking dye casts a shadow and the stain drains from the bottom. Also a chemiluminescent Western blot whose light comes up and burns out, and a Coomassie SDS-PAGE gel that is run, stained and destained.

<p style="display:flex;gap:4px"><img src="gallery/frames/gel_doc_01.png" width="24%"> <img src="gallery/frames/gel_doc_02.png" width="24%"> <img src="gallery/frames/gel_doc_03.png" width="24%"> <img src="gallery/frames/gel_doc_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![gel-image](https://img.shields.io/badge/gel--image-ADD3FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF)

**Experiment guide:** The DNA gel opens in the middle of its run and finishes within a minute; press Reset (or call start_electrophoresis()) to load it again and watch it run from the wells. Size unknown fragments against the ladder, lane by lane: the gel smiles, so compare with the nearest ladder lane. Quantify bands by background-corrected volume, and lower the exposure first: white bands are saturated. On a blot, Reset adds fresh substrate; image early, because the strongest bands use it up first. get_ground_truth()['bands'] lists every band with its loaded amount and its position in the present view. Zoom in with the Objective and move the XYStage to inspect single lanes.

**Devices:** Objective — Switches imaging magnification (10x full gel overview, 20x/40x zoomed lane detail) | XYStage — Moves the tray under the camera to look around when zoomed in; at 10x the whole gel is in view and the stage stays centred | Reset — Loads the gel again and starts the run from the wells (blot: adds fresh ECL substrate)

**Parameters:** `n_lanes` (Number of gel lanes (default 10 for DNA agarose, 8 for Western/Coomassie)) · `gel_type` (Gel type: 'dna'/'agarose' (default monochrome UV/SYBR), 'western', or 'coomassie') · `experiment` (Preset name ('dna_default', 'pcr', 'restriction_digest', 'cloning', 'rt_pcr', 'apoptosis', 'signaling', 'expression', 'dose_response') or custom dict) · `migration_progress` (How far the run has gone at the start, 0.02 to 1 (default 0.42 for DNA, otherwise 1 = finished)) · `migration_speed` (Run progress per second (default 0.014: about 70 s from well to end))

## histology

*H&E-stained tissue section — Brightfield histopathology (RGB output)*

One continuous H&E slide of colon wall, several millimetres wide: crypts, immune cells, muscle, collagen, vessels, ganglia and fat, or an adenoma or carcinoma in their place. Hematoxylin and eosin are also available as separate channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/histology_01.png" width="24%"> <img src="gallery/frames/histology_02.png" width="24%"> <img src="gallery/frames/histology_03.png" width="24%"> <img src="gallery/frames/histology_04.png" width="24%"></p>

![static](https://img.shields.io/badge/static-CBCBCC) ![H-and-E](https://img.shields.io/badge/H--and--E-ADD3FF) ![hematoxylin](https://img.shields.io/badge/hematoxylin-ADD3FF) ![eosin](https://img.shields.io/badge/eosin-ADD3FF)

**Experiment guide:** A fixed, stained section of the large bowel. Start at 10x and drive the stage: from the gut lumen down through the crypts, the muscularis mucosae and the submucosa with its vessels and fat. Then go to 40x, turn the focus through the 4 um section and look for plasma cells, eosinophils and mitoses. Compare grades 0 to 3 to see glands lose their order. The hematoxylin channel is a good start for a nucleus segmentation; get_nuclei_labels() and get_gland_mask() give the matching masks. Fold lines, knife scores, dust and an air bubble are part of the slide, as in real life.

**Parameters:** `tissue_type` (Where the stage is parked: 'glandular' (default), 'epithelium', 'connective', 'adipose', 'mixed') · `grade` (0 normal mucosa (default), 1 adenoma, 2 moderately and 3 poorly differentiated carcinoma) · `n_nuclei` (Cellularity of the connective tissue (default 200; more is a denser infiltrate)) · `seed` (Another seed is another patient and another staining batch (default 42))

## lipid_droplet

*Hepatocytes with intracellular lipid droplets — Phase-contrast + epifluorescence*

A living hepatocyte monolayer that stores and burns fat. Lipid droplets are solid spheres in three dimensions: they tremble, crowd, dent the nucleus and drain into each other, next to bile canaliculi, mitochondria, binucleate cells and the odd dead cell. Lean and steatotic cells sit side by side, and drugs fill or empty them within a minute.

<p style="display:flex;gap:4px"><img src="gallery/frames/lipid_droplet_01.png" width="24%"> <img src="gallery/frames/lipid_droplet_02.png" width="24%"> <img src="gallery/frames/lipid_droplet_03.png" width="24%"> <img src="gallery/frames/lipid_droplet_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![bodipy-channel](https://img.shields.io/badge/bodipy--channel-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Watch hepatocytes store and burn fat. Some cells are lean, others steatotic (fatty) with crowds of droplets that touch, drain into each other and dent the nucleus. Switch Perfusion to Drug (oleic acid) and droplets light up and swell within a minute; Drug_B (forskolin) melts them away again. In phase contrast turn the focus: the bright beads with a dark rim invert. Segment droplets in the BODIPY channel, nuclei in DAPI and cells in the membrane channel, and compare with sim.label_images().

**Devices:** Temperature — Higher temperature speeds up lipid metabolism and all movement; 4 °C nearly stops them | Perfusion — Drug = oleic acid (droplets appear and grow), Drug_B = forskolin (droplets shrink), Wash = medium, Fix = stops the sample

**Parameters:** `n_cells` (Number of hepatocytes (default 25)) · `steatotic_fraction` (Fraction of steatotic cells (default 0.4))

## microfluidics

*Chemotactic amoeboid cells in a two-inlet PDMS Y-junction microfluidic chip — Phase-contrast + epifluorescence (DAPI + fluorescein)*

Two-pump PDMS Y-junction microfluidic chemotaxis simulator with a live 2D Stokes/Poiseuille advection-diffusion PDE and gradient-sensing amoeboid cells. PumpTop delivers clear buffer (C=0) and PumpBottom delivers fluorescein-tagged chemoattractant (C=1); adjusting their ratio steers the laminar interface and directs cell migration, while stopping both pumps triggers pure Fickian diffusion. The neutrophils crawl with a thin lamella and pseudopods in front and a contracting tail, squeeze past each other and push red blood cells aside; new ones float in, sink, stick and spread, and strong flow tears some off. The chip looks cast by hand and used: ragged, leaning PDMS walls, residue in the corners, trapped air that shrinks slowly, and other flaws at each stage position (an unbonded patch, a cut, dust, a fingerprint); each seed is another chip.

<p style="display:flex;gap:4px"><img src="gallery/frames/microfluidics_01.png" width="24%"> <img src="gallery/frames/microfluidics_02.png" width="24%"> <img src="gallery/frames/microfluidics_03.png" width="24%"> <img src="gallery/frames/microfluidics_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![fluorescein](https://img.shields.io/badge/fluorescein-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![PumpTop](https://img.shields.io/badge/PumpTop-DBC8FF) ![PumpBottom](https://img.shields.io/badge/PumpBottom-DBC8FF)

**Experiment guide:** Control two independent inlet syringe pumps (PumpTop = clear buffer, PumpBottom = green fluorescein chemoattractant; states: Off, Slow, Medium, Fast) to sculpt the 2D laminar concentration gradient inside the PDMS Y-junction chip. Equal flow (Medium/Medium) centers the laminar boundary at the midline, broadening downstream by transverse diffusion. Raising PumpBottom relative to PumpTop shifts the chemoattractant stream upward, and cells at its edge gradually turn and crawl into it; reversing the ratio drives downward migration. The flow follows a pump change within a few seconds (compliance of tubing and PDMS). Cells far from the interface sense no gradient and wander at random. Higher total flow (Fast/Fast) sharpens the boundary (high Péclet number), whereas stopping both pumps (Off/Off) lets the flow run down, so remaining dye diffuses flat by Fick's 2nd law, cells transition to unbiased random exploration, and floating bodies sink or only show Brownian motion. Fast flow also washes weakly attached cells off the glass. For segmentation: DAPI separates neutrophils (lobed nuclei) from red blood cells and debris, which have none. Move the stage up or down to inspect the PDMS on both sides of the channel.

**Devices:** Temperature — Scales chemotactic crawling motility (Q10 ~ 1.6) and molecular diffusion | PumpTop — Upper inlet buffer pump (Off/Slow/Medium/Fast); higher rate pushes the chemoattractant interface downward | PumpBottom — Lower inlet fluorescein-chemoattractant pump (Off/Slow/Medium/Fast); higher rate shifts the green stream upward

**Parameters:** `n_cells` (Number of chemotactic cells; about 30 are on the glass, the others arrive or drift by (default 36)) · `channel_width` (Main observation chamber height in pixels (default 152)) · `pump_top` (Initial PumpTop state: Off, Slow, Medium, Fast (default Medium)) · `pump_bottom` (Initial PumpBottom state: Off, Slow, Medium, Fast (default Medium)) · `diffusion_coeff` (Fluorescein molecular diffusivity in px²/s (default 24.0)) · `chemotaxis_strength` (Receptor-occupancy chemotactic steering gain (default 1.0))

## mito

*Spread mammalian cells (COS-7 / U2OS like) with MitoTracker Green + TMRM mitochondria, DAPI nuclei and refractile cytoplasm — Phase contrast plus three-channel 60x fluorescence, live*

A living mitochondrial network in three to five spread cells on glass: sausage-shaped tubules of varying caliber that lie along the microtubules, bend and slide in the stirred cytoplasm, press against each other, pull thin tubules out, fuse tip to tip or tip to side and divide at a visible neck. MitoTracker Green reports matrix mass, TMRM the membrane potential of every single mitochondrion, DAPI the nuclei, and phase contrast the cells with their vesicles and droplets. An uncoupler swells and beads the network and takes the potential away; the washout knits it back.

<p style="display:flex;gap:4px"><img src="gallery/frames/mito_01.png" width="24%"> <img src="gallery/frames/mito_02.png" width="24%"> <img src="gallery/frames/mito_03.png" width="24%"> <img src="gallery/frames/mito_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![MitoTracker](https://img.shields.io/badge/MitoTracker-ADD3FF) ![TMRM](https://img.shields.io/badge/TMRM-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Open on the dual-stained field: perinuclear mitochondria are dense and partly out of focus, the peripheral ones lie flat, sharp and well separated along the microtubules. Fusion and fission happen somewhere in the field every few seconds, so a time lapse of a minute already shows both; tubules are pulled out behind a motor and either retract or fuse, and single mitochondria flicker in TMRM while keeping their MitoTracker signal. Compare the two channels to tell mass from potential. Switch Perfusion to Drug (CCCP): the potential collapses, the dye it held glows briefly in the cytosol and leaves the cell, and the network beads up into swollen spheres and rings within a minute. Drug_B (oligomycin) is milder. Wash or Off brings the potential back and the cell goes through a fusion-dominant phase that re-knits the reticulum. Fix freezes the sample for a still. The ground truth carries per-cell outlines, nuclei, event positions and a per-mitochondrion label mask, so segmentation and tracking exercises can be scored.

**Devices:** Perfusion — Drug perfuses CCCP (potential collapses, tubules swell and bead up, TMRM redistributes into the cytosol and leaves the cell); Drug_B perfuses oligomycin (milder, partial); Wash/Off washes the drug out, the potential returns and a fusion-dominant phase re-knits the network; Fix arrests all motion | Temperature — Q10 ~ 2 on motor runs, fission, fusion and the stirring of the cytoplasm (37 C is the reference) | Modality — widefield_scout shows the out-of-focus haze of the whole cell, confocal sections it away, sted_burst sharpens MitoTracker at the cost of fast bleaching | DeformableMirror — Zernike aberrations or their correction | SIMPattern — Structured illumination stripes

**Parameters:** `n_tubules` (Mitochondria in the field at the start, scaled with the world area (default 520)) · `fragmentation` (Fraction that starts as short pieces rather than tubules, 0-1 (default 0.0)) · `fission_rate` (Multiplier on the baseline rate of neck formation (default 0.03 = x1)) · `fusion_rate` (Multiplier on the baseline rate of tip docking (default 0.03 = x1)) · `n_cells` (Cells fully inside the field; their neighbours reach in from outside (default 3))

## neuron

*Primary hippocampal neurons (DIV 14) on an astrocyte layer — Phase-contrast / DIC + 2-channel epifluorescence + SLM ChR2 optogenetics*

Living hippocampal neurons, about two weeks in vitro, on a carpet of astrocytes. Dendrites, spines, axons with boutons and growth cones are elastic, moving structures drawn afresh in every frame. Membrane potential, spikes and calcium are computed for every neuron, dendrite and spine. Phase contrast (DIC, brightfield and darkfield on a MicroscopeRig), a MAP2-GFP/GCaMP6f channel and synaptophysin-mScarlet3 show the same cells. Microglia crawl through the network and clear debris.

<p style="display:flex;gap:4px"><img src="gallery/frames/neuron_01.png" width="24%"> <img src="gallery/frames/neuron_02.png" width="24%"> <img src="gallery/frames/neuron_03.png" width="24%"> <img src="gallery/frames/neuron_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![MAP2-GFP](https://img.shields.io/badge/MAP2--GFP-ADD3FF) ![synaptophysin](https://img.shields.io/badge/synaptophysin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** MAP2-GFP: watch single neurons fire and, every few seconds, the whole network burst together; the signal rises fast and fades slowly, and runs from the soma into the dendrites. At 40x and 100x look for spines and for single synapses that light up on their own. Synaptophysin: boutons sit along axons where they touch dendrites, vesicle packets travel both ways, pause at boutons and turn round. Phase contrast: find growth cones with moving filopodia, crawling microglia that push neurites aside, glial nuclei and mitochondria, debris and gaps in the glial layer; focus through soma, neurites and glia with the Z stage. Aim the SLM at one soma (core.setSLMImage + core.displaySLMImage): it fires, and its postsynaptic partners follow some tenths of a second later. Perfusion 'Drug' (TTX) stops all spikes while single synapses and transport go on; 'Drug_B' (bicuculline) turns the activity into large synchronous bursts; 'Wash' restores it. sim.get_label_image('soma' | 'nucleus' | 'neuron') returns the true segmentation of the present view.

**Devices:** SLM — ChR2: blue light on a soma depolarises the neuron for as long as it is lit; it fires, calcium rises within a few tenths of a second and spreads into the dendrites, and connected neurons follow | Perfusion — 'Drug' washes in TTX (Na+ channels blocked: no action potentials, miniature synaptic events and transport continue); 'Drug_B' washes in bicuculline (GABA_A blocked: large synchronous bursts); 'Wash' or 'Off' removes the drug; 'Fix' stops everything | Temperature — Q10 of about 2.4 for firing, calcium decay, motility and vesicle transport | Modality — Switches optical PSF and bleaching profile (widefield_scout, confocal, sted_burst) | DeformableMirror — Adds or corrects wavefront aberrations; boutons and spines are good test objects | SIMPattern — Structured illumination for super-resolution of spines and boutons

**Parameters:** `n_neurons` (Number of neurons in the field (default 8)) · `world_size` (World size in pixels (default 512; 1 px is about 0.5 um)) · `seed` (Deterministic random seed (default 42))

## optogenetic

*Migrating fibroblasts with the light-activated Rac1 switch PA-Rac1 — Phase-contrast + epifluorescence*

Crawling fibroblasts whose shape emerges from a phase field, wave-pinning Rac and adhesions fixed to the glass. They ruffle, drag tails that stick and snap back, push each other aside, divide and die. Light from the SLM activates Rac (PA-Rac1): the lit edge protrudes and the rest of the cell lets go and follows.

<p style="display:flex;gap:4px"><img src="gallery/frames/optogenetic_01.png" width="24%"> <img src="gallery/frames/optogenetic_02.png" width="24%"> <img src="gallery/frames/optogenetic_03.png" width="24%"> <img src="gallery/frames/optogenetic_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF)

**Experiment guide:** Watch the thin, ruffling front, the lagging nucleus and the retraction fibres that stay on the glass; one cell is dividing when the lamp goes on. Then draw light with the SLM: a spot on one edge turns a cell within seconds, and a spot kept just ahead of each nucleus (segment DAPI, shift, project, repeat) steers the whole dish. Light in the middle of a cell or on a rounded one does little - find out why.

**Devices:** SLM — Activates Rac where light falls: the lit edge protrudes, the dark rest of the cell contracts and lets go. Stays on until the pattern changes

**Parameters:** `n_cells` (Number of cells (default 30)) · `world_size` (World size in pixels (default 600)) · `base_radius` (Cell size: radius in pixels of a small spread cell (default 20))

## organoid

*Mouse small-intestinal organoids in Matrigel — Brightfield + epifluorescence*

Living intestinal organoids in a Matrigel dome. Crypts bud and elongate, crypt cells divide at the lumen side of the wall, old villus cells are shed into the dark lumen content. Focus through the volume from pole to pole; E-cadherin marks cell junctions, DAPI the nuclei.

<p style="display:flex;gap:4px"><img src="gallery/frames/organoid_01.png" width="24%"> <img src="gallery/frames/organoid_02.png" width="24%"> <img src="gallery/frames/organoid_03.png" width="24%"> <img src="gallery/frames/organoid_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![E-cadherin](https://img.shields.io/badge/E--cadherin-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Start at 10x in brightfield: one organoid, its neighbours at other heights, and debris in the gel. Focus from -100 to +100 um to see the wall change from cobblestones (pole) to a ring of columns (equator). At 40x the field opens on a crypt: watch nuclei rise to the lumen side, divide and return (DAPI), and cells being squeezed out into the lumen (E-cadherin). Perfuse Drug (forskolin) to swell the lumen, then Wash and count the new crypts. Exercises: segment and count nuclei per plane, measure swelling curves, reconstruct the volume from a z-stack.

**Devices:** Perfusion — Drug = forskolin: the lumen swells within about 30 s and the wall gets thin; after wash-out it collapses and folds out new crypts. Drug_B = inflammatory cytokine: villus cells die and are shed. Fix = life stops until Reset | Temperature — Pace of life (twice as fast at 37 C as at 20 C); 42 C kills cells; at 4 C the gel melts and the organoids sink

**Parameters:** `outer_radius` (Organoid outer radius in um (default 120)) · `n_cells` (Requested cell number; sets the cell width within its natural range (default 400)) · `n_buds` (Crypts that have already grown out at the start; 0 = young cyst about to bud (default 0))

## plant_cell

*Living Elodea leaf (aquatic plant cells) — Brightfield RGB + epifluorescence (DAPI, Calcofluor-White, chlorophyll autofluorescence)*

Living leaf of the waterweed Elodea, two cell layers thick, as on the classic classroom slide: brick-like cells in files, lens-shaped chloroplasts that stream along the walls and through strands across the vacuole (cyclosis), a faint nucleus, diatoms, bacteria and air bubbles in the mount, and reversible plasmolysis in salt water.

<p style="display:flex;gap:4px"><img src="gallery/frames/plant_cell_01.png" width="24%"> <img src="gallery/frames/plant_cell_02.png" width="24%"> <img src="gallery/frames/plant_cell_03.png" width="24%"> <img src="gallery/frames/plant_cell_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![Calcofluor-White](https://img.shields.io/badge/Calcofluor--White-ADD3FF) ![chlorophyll](https://img.shields.io/badge/chlorophyll-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Watch the chloroplasts in brightfield: seen from the face they are discs with visible grana, seen from the side they are slim lenses pressed along the walls. They stream at different speeds, squeeze past each other and pile up; some ride on thin strands through the vacuole. Turn the focus to find the second cell layer below. The chlorophyll channel shows the red autofluorescence of the chloroplasts, Calcofluor-White the cellulose walls, DAPI the nuclei. Set the Perfusion device to 'Drug' (salt water): within seconds the protoplast lets go of the wall, first in the corners, turns concave, then rounds up, still tied to the wall by thin Hechtian strands. A brown, dead cell does not react. 'Wash' or 'Off' brings back pond water: the protoplasts swell until they fill their cells again. Exercises: segment the walls or the chloroplasts, measure streaming speed with a kymograph, plot protoplast area over time.

**Devices:** Perfusion — Perfusion='Drug' delivers salt water: the protoplasts shrink away from the wall, chloroplasts crowd together, Hechtian strands stretch, streaming slows; 'Drug_B' does the same more weakly; 'Wash' (fast) or 'Off' returns pond water and the cells swell back; 'Fix' stops all movement.

**Parameters:** `world_size` (World size in pixels (default 512)) · `cell_length_range` (Length range of the upper cells in px (default (135, 195))) · `cell_width_range` (Width range of the upper cells in px (default (68, 92))) · `wall_thickness` (Cell wall thickness in px (default 8.5)) · `staining` (Tissue contrast mode: 'elodea' (default living green leaf), 'iodine', 'toluidine', or 'unstained')

## plate_reader

*96-well microplate (absorbance / fluorescence) — Plate reader heatmap + plate photography*

Simulates a microplate reader with a camera. Two channels give one absorbance or fluorescence value per well; the photo channel shows the 96-well plate itself while the assay runs: reagent is dispensed column by column, colour streaks through the wells and develops to the endpoint. Channels vary by assay preset (viability, ELISA, Bradford, etc.).

<p style="display:flex;gap:4px"><img src="gallery/frames/plate_reader_01.png" width="24%"> <img src="gallery/frames/plate_reader_02.png" width="24%"> <img src="gallery/frames/plate_reader_03.png" width="24%"> <img src="gallery/frames/plate_reader_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![primary](https://img.shields.io/badge/primary-ADD3FF) ![reference](https://img.shields.io/badge/reference-ADD3FF) ![photo](https://img.shields.io/badge/photo-ADD3FF) ![Channel](https://img.shields.io/badge/Channel-DBC8FF) ![Assay](https://img.shields.io/badge/Assay-DBC8FF)

**Experiment guide:** Choose an assay preset (viability, ELISA, Bradford, kinase, luminescence). It sets the wavelengths, the dyes and the dose-response curves. Watch the photo channel: the assay runs by itself and is finished after about 45 s. Then:
  - take a reading (primary minus reference) and fit IC50 and Z' from the 8x12 image;
  - find the 96 wells in the photo, measure their colour and compare it with the reading;
  - take readings while the colour develops and see when the curve is good enough;
  - look for outliers: the photo shows why a well is off (missed by the pipette, too little volume, lint and bubbles).

**Devices:** Assay — Run: normal speed; Fast-forward: 8 times faster; Restart: play the assay again from the first drop; Endpoint: skip to the finished plate

**Parameters:** `assay_type` (Assay preset: 'viability', 'elisa', 'bradford', 'kinase', 'fluorescence' (CellTiter-Glo luminescence) (default 'viability')) · `kinetic` (True: the assay develops after opening (default in setup_plate_reader); False: the plate is finished and readings are the endpoint (default in create_sim))

## pollen_tube

*Germinating pollen tubes (continuous in vitro tip-growth assay) — Brightfield (DIC / oblique) + GCaMP-like tip Ca2+ fluorescence*

Live in vitro germination culture of pollen in a drop of medium: about 10 grains that cycle through hydration, germination, growth and death, among folded, hollow and burst grains that never germinate. Tubes meander and extend only at the tip, in pulses (period ~25 steps, +/-55%), while the older wall stays put. Organelles stream in a reverse fountain behind the clear zone, the vegetative nucleus and generative cell follow the tip, and callose plugs seal off the emptied old part. Tips that meet a tube or a grain are deflected and slide along it, or climb over it. The tip-focused Ca2+ gradient pulses with growth and lags it slightly. Spent tubes stop or burst, spill their cytoplasm, float off and are replaced by new grains.

<p style="display:flex;gap:4px"><img src="gallery/frames/pollen_tube_01.png" width="24%"> <img src="gallery/frames/pollen_tube_02.png" width="24%"> <img src="gallery/frames/pollen_tube_03.png" width="24%"> <img src="gallery/frames/pollen_tube_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![calcium](https://img.shields.io/badge/calcium-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF)

**Experiment guide:** Run continuous timelapses at 10x or 20x (30-300+ steps), zoom in to 40x or 100x for streaming and the clear zone. In the calcium channel a threshold finds the active tips; link them over time to quantify:
  - the pulsing extension rate dL/dt (px/step) and its period
  - the phase of tip Ca2+ relative to growth (it lags by ~0.1 period) and the decay length of the gradient
  - germination: Ca2+ marks the pore ~14 steps before the tube emerges
  - streaming, from kymographs along a tube in brightfield at 40x
  - encounters: which tips slide along an obstacle, which climb over it
  - pharmacology via Perfusion: apply Drug, Drug_B or Fast, then Wash.

**Devices:** Perfusion — Effects set in and wash out over ~10-20 steps. Drug (latrunculin B): growth stalls at 0.05x, pulses and Ca2+ gradient fade, organelles invade the clear zone and the tip swells; after a wash the tube grows on and leaves a bulge; Drug_B (BAPTA-AM): Ca2+ gradient drops to 0.35x, pulses stop, growth creeps at 0.22x; Fast (hypo-osmotic flow): tips swell slightly and burst often, spilling cytoplasm; Off/Slow/Medium/Wash: normal growth.

**Parameters:** `n_tubes` (Number of cycling pollen tube slots (default 10)) · `base_growth_rate_px` (Mean tip extension per step in world px (default 1.4)) · `oscillation_period_steps` (Cycle period (default 25)) · `oscillation_amplitude` (+/- fraction of base rate (default 0.55)) · `tube_width_px` (Tube diameter in world px (default 7.5)) · `ca_decay_length_px` (Tip-gradient e-folding distance (default 12)) · `ca_phase_lead` (Phase of tip Ca relative to growth in radians, negative = lag (default -0.65)) · `continuous` (Run continuous staggered-germination & turnover mode (default True)) · `seed` (RNG seed)

## reaction_diffusion

*MinD/MinE proteins on a supported lipid bilayer (Gray–Scott reaction–diffusion) — TIRF fluorescence (MinD-GFP, MinE-mScarlet) and label-free interference reflection*

Min protein waves on a supported lipid bilayer: MinD (U) paints the membrane, bands of MinE (V) sweep through and strip it. Gray-Scott reaction-diffusion with adjustable feed/kill rates (F, K) on a real, patchy membrane: holes, a scratch, second-layer islands, stuck vesicles and drifting debris.

<p style="display:flex;gap:4px"><img src="gallery/frames/reaction_diffusion_01.png" width="24%"> <img src="gallery/frames/reaction_diffusion_02.png" width="24%"> <img src="gallery/frames/reaction_diffusion_03.png" width="24%"> <img src="gallery/frames/reaction_diffusion_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![both-species](https://img.shields.io/badge/both--species-ADD3FF) ![activator-U](https://img.shields.io/badge/activator--U-ADD3FF) ![inhibitor-V](https://img.shields.io/badge/inhibitor--V-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![SLM-Mode](https://img.shields.io/badge/SLM--Mode-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Watch waves of MinE chase MinD across the membrane: they curl into spirals, annihilate where they meet and bend around holes in the bilayer. Measure wave speed, period and wavelength from a kymograph. Other presets give spots that divide, stripes and labyrinths; choose your own feed and kill rates (F, K) to map which rates give which pattern. Draw with the SLM: 'excite' starts a pattern where the light falls, 'inhibit' erases it. Warm the stage and the waves become faster and more closely spaced; at 4 °C they stall. Segment the MinE bands in 'inhibitor-V' and compare with get_wave_mask().

**Devices:** SLM — Changes the local reaction rates where the light falls; the effect fades within seconds | SLM-Mode — excite: more feed and released MinE start a pattern; inhibit: higher kill rate erases it | Temperature — Warm: faster, tighter waves. Cold: slow and broad; below about 9 °C the lipid gels and they stall

**Parameters:** `grid_size` (Side of the simulated area in µm (default 640: larger than the 10x view, so nothing repeats in a frame)) · `preset` ('waves' (default), 'spirals', 'spots', 'stripes', 'mitosis', 'coral', 'labyrinth') · `F` (Feed rate: how fast MinD refills the membrane (default depends on preset)) · `K` (Kill rate: how fast MinE falls off (default depends on preset)) · `steps_per_snap` (Model time per simulated second, i.e. playback speed (default depends on preset))

## sperm

*Motile human-like spermatozoa (semen in a 20 um CASA wet-mount chamber) — Negative phase-contrast CASA + epifluorescence (Hoechst/DAPI chromatin)*

Live human-like semen in a 20 um deep wet mount, seen by a CASA microscope: about 55 sperm per 512x512 um field in negative phase contrast and Hoechst/DAPI. Heads roll and flash, tails beat in 3D and run through focus. Progressive, hyperactivated, circling and immotile cells mix with misshapen ones (coiled, bent, double-headed, headless), a clump with glued cells tugging at it, leukocytes, an epithelial cell on the glass and drifting debris. Cells collide, push and dent each other; the slide continues in every direction.

<p style="display:flex;gap:4px"><img src="gallery/frames/sperm_01.png" width="24%"> <img src="gallery/frames/sperm_02.png" width="24%"> <img src="gallery/frames/sperm_03.png" width="24%"> <img src="gallery/frames/sperm_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF)

**Experiment guide:** One step (dt=1) is 0.1 s of sample time, so the live view is a tenfold slow motion. Acquire a 30-100 frame timelapse at 10x or 20x (dt=0.25-0.5, 25-50 ms/frame) at 37 C. Detect the bright heads (or the DAPI nuclei), link nearest-neighbour tracks and compute the WHO 6th-edition CASA metrics:
  - VCL (curvilinear velocity): total point-to-point path length / time (um/s)
  - VSL (straight-line velocity): start-to-end net displacement / time (um/s)
  - VAP (average path velocity): smoothed-path length / time (um/s)
  - ALH (amplitude of lateral head displacement): lateral sway about VAP (um)
  - BCF (beat-cross frequency): flagellar beat crossing rate (Hz)
  - LIN (linearity): VSL / VCL (rapid progressive > 0.55; hyperactivated < 0.5)
Then try what makes real CASA hard: tell round cells and loose heads from sperm (DAPI helps: leukocytes have lobed or large nuclei), keep identities through crossings, and deal with cells that leave the focal plane. sim.get_motility_state() gives the truth, with pixel_positions and cell_ids for the current view. Compare with 20 C, with Perfusion=Drug (viscous medium) and Drug_B (hyperactivation), or follow one cell with the stage.

**Devices:** ZStage — Moves the focal plane through the 20 um film (z in [-10, +10] um). Swimmers keep to layers near the middle; the epithelial cell, dirt and some dead cells lie on the glass at -10. Defocused heads turn into rings and finally reverse their contrast. | Temperature — Sets the beat rate (Q10 ~ 2.1) and with it swimming speed: fast at 37 C, sluggish at 20 C, almost still at 4 C, reversible. Above 40 C motility suffers. | Perfusion — Drug = methylcellulose: viscous medium, slow beat, no rolling, little progress. Drug_B = bicarbonate/caffeine: hyperactivation, deep one-sided whips and star-shaped tracks (high VCL and ALH, low LIN). Both act gradually and wash out with Wash/Off. Fix = aldehyde: cells stiffen within a second in the pose they had, for good.

**Parameters:** `n_sperm` (Number of sperm on the simulated 672x672 um patch (default 96, about 55 per 10x field)) · `head_length_px` (Mean head length in um (default 8.2)) · `head_width_px` (Mean head width seen face-on in um (default 4.5)) · `tail_length_px` (Mean flagellum length in um (default 54)) · `beat_frequency_hz` (Mean flagellar beat frequency at 37 C in Hz (default 13.5)) · `wave_wavelength_px` (Wavelength of the flagellar wave in um (default 42)) · `subpop_fractions` (Weights of the classes (progressive, hyperactivated, circular, immotile)) · `seed` (RNG seed)

## spheroid

*Multicellular tumour spheroid (MTS) — Brightfield + epifluorescence*

Living three-dimensional tumour spheroid: cells divide in the oxygenated rim, creep inwards, die in the necrotic core and shed from the surface. Live/dead staining with Calcein-AM and propidium iodide; focus through the volume with the z-stage.

<p style="display:flex;gap:4px"><img src="gallery/frames/spheroid_01.png" width="24%"> <img src="gallery/frames/spheroid_02.png" width="24%"> <img src="gallery/frames/spheroid_03.png" width="24%"> <img src="gallery/frames/spheroid_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![Calcein-AM](https://img.shields.io/badge/Calcein--AM-ADD3FF) ![propidium-iodide](https://img.shields.io/badge/propidium--iodide-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Focus through the ball from its lower cap (z about -75 um) to the equator (z = 0): the cap is a crisp carpet of living cells, the equator a green ring around a dark core, and the image fades and blurs with depth because the light has to cross more tissue. Calcein-AM labels living cells, propidium iodide the condensed nuclei of dead ones. Watch the rim at 40x: cells round up, line up their chromosomes and divide within a minute, while dying cells bleb and drop off. Add a drug with sim.apply_drug('doxorubicin') (red by itself, reaches only the outer cells), 'cisplatin' (hits dividing cells) or 'staurosporine' (kills all layers) and measure how the live rim shrinks. Useful for spheroid and cell segmentation, viability gradients and z-stack analysis; sim.get_ground_truth(), sim.get_section_labels() and sim.get_z_profile() give the true answer.

**Parameters:** `radius` (Spheroid radius in pixels (default 80)) · `n_cells` (Total number of cells (default 2000)) · `necrotic_fraction` (Fraction of necrotic core (default 0.45))

## spt

*GFP-tagged membrane protein at single-molecule density in spread cells on glass — 100x TIRF + widefield epifluorescence, sCMOS camera (grayscale)*

Single fluorescent molecules on living cells under a 100x/1.49 TIRF microscope: free, corral-confined and motor-driven motion with known ground truth, blinking, single-step photobleaching and replenishment, vesicle fusion, moving cell edges, fiducial beads and stage drift.

<p style="display:flex;gap:4px"><img src="gallery/frames/spt_01.png" width="24%"> <img src="gallery/frames/spt_02.png" width="24%"> <img src="gallery/frames/spt_03.png" width="24%"> <img src="gallery/frames/spt_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![widefield](https://img.shields.io/badge/widefield-ADD3FF) ![TIRF](https://img.shields.io/badge/TIRF-ADD3FF) ![Illumination](https://img.shields.io/badge/Illumination-DBC8FF)

**Experiment guide:** Opens at 100x in TIRF on a cell with trackable single molecules. Record a movie, detect the spots, link them, and tell three kinds of motion apart by their mean squared displacement: free diffusion (straight line), confinement in a corral (levels off) and transport along microtubules (curves up). A maximum projection over 10 s already shows clouds, tight dots and tracks. Then look closer: count bleaching steps to find dimers, watch vesicles fuse at the cell edge with a flash, use the bright immobile beads to correct the slow stage drift, lengthen the exposure to see motion blur, double the laser intensity for brighter but shorter-lived molecules. Switch Illumination to Widefield to see why TIRF is needed, or go down to 10x to find the cells around: most are untransfected, a few express so much that single molecules can no longer be told apart.

**Devices:** Illumination — Switches between TIRF (evanescent field, only the lowest ~0.1 µm of the cell lights up) and Widefield (the whole cell body adds out-of-focus haze) | Objective — 100x/1.49 for single-molecule TIRF, 40x for the whole cell, 20x and 10x (too low an aperture for total reflection) to survey the culture

**Parameters:** `n_free` (Freely diffusing molecules on the tracked cell (default 105)) · `n_confined` (Molecules confined to membrane corrals (default 60)) · `n_directed` (Vesicles transported along microtubules (default 30)) · `D_free` (Free diffusion coefficient in µm²/s (default 0.1)) · `bleach_rate` (Photobleaching rate per fluorophore in s⁻¹ at normal laser power (default 0.002)) · `replenish_rate` (Rate at which bleached molecules are replaced in s⁻¹ (default auto-balanced 3x bleach_rate))

## stress_granule

*Adherent human cells with G3BP1-GFP stress granule reporter — Phase contrast + widefield epifluorescence*

Spread, crawling cells that express the stress granule protein G3BP1-GFP. Without stress the protein is dissolved: a soft glow that is brightest where the cell is thick, with a dark nucleus and dark vesicles. Under arsenite, heat or light it condenses into many small droplets that jiggle, ride along microtubules, touch, fuse and round up while the glow between them fades, and it dissolves again after washout.

<p style="display:flex;gap:4px"><img src="gallery/frames/stress_granule_01.png" width="24%"> <img src="gallery/frames/stress_granule_02.png" width="24%"> <img src="gallery/frames/stress_granule_03.png" width="24%"> <img src="gallery/frames/stress_granule_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![granule-channel](https://img.shields.io/badge/granule--channel-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF)

**Experiment guide:** Start in 'granule-channel' at 20x or 40x and watch one full cycle in about a minute and a half. At 37 C without drug the G3BP1-GFP is diffuse; now and then one or two cells show a short spontaneous episode. Trigger assembly with (1) heat shock: Temperature >= 42 C; (2) arsenite: Perfusion='Drug' (state 4) or 'Drug_B' (state 5), or Fluidics='drug_A'/'drug_B'; (3) light: project an SLM mask, only illuminated cells respond; or (4) sim.set_stress_granule_active(True). First specks appear after about 10 s, by 30 s there are dozens per cell, and then their number falls while their size grows, because they fuse and compete for the same protein. Measure this together with the falling intensity of the cytosol. Return to 37 C and wash (Perfusion 'Off'/'Medium'/'Wash', Fluidics 'buffer'/'wash') and everything dissolves within 20-30 s; the cycle can be repeated. Cells differ in expression level and in how early they respond. sim.get_stress_granule_state() returns counts, sim.get_granules() positions and radii, and sim.get_label_masks() cell, nucleus and granule labels of the current view to score a segmentation.

**Devices:** Temperature — Heat shock (>=42 C) makes G3BP1 condense into granules; back at 37 C they dissolve. In the cold all movement slows down | Perfusion — States 'Drug' (4) / 'Drug_B' (5) deliver arsenite, which induces assembly; 'Off' (0) / 'Medium' (1) / 'Wash' (6) wash it out and the granules dissolve; 'Fix' (8) stops all movement | Fluidics — Reagents 'drug_A'/'drug_B' induce assembly; 'buffer'/'wash' lets the granules dissolve | SLM — Light induces granules only where the mask hits a cell; they dissolve once the mask is cleared

**Parameters:** `n_cells` (Number of cells in the 512 x 512 um field (default 40)) · `formation_rate` (How fast granules nucleate and grow (default 0.42)) · `dissolution_rate` (How fast they dissolve after washout (default 0.09)) · `max_foci_per_cell` (Most granules in one cell (default 36))

## volvox

*Volvox carteri (colonial green alga) — Brightfield + epifluorescence*

A drop of pond water with living Volvox carteri spheroids: transparent balls of about a thousand flagellated cells that swim, roll, bump into each other, raise the next generation inside and hatch. Every cell is imaged at its own depth, so focusing up and down sections through the spheroid.

<p style="display:flex;gap:4px"><img src="gallery/frames/volvox_01.png" width="24%"> <img src="gallery/frames/volvox_02.png" width="24%"> <img src="gallery/frames/volvox_03.png" width="24%"> <img src="gallery/frames/volvox_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![chlorophyll](https://img.shields.io/badge/chlorophyll-ADD3FF) ![pherophorin](https://img.shields.io/badge/pherophorin-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Start at 10x: one spheroid sits in the middle, a mother that is about to hatch and one whose embryos are dividing are nearby (first release after about 20 s, the central one after about 50 s). At 20x focus through a spheroid with the Z stage: upper cell layer, equator with flagella and juveniles, lower layer. At 40x follow the embryos: cleavage, inversion (they turn themselves inside out) and growth. Project a spot of light with the SLM and the spheroids turn and swim towards it. After the release of her daughters a mother bleaches, sinks and falls apart. Chlorophyll shows the chloroplasts, pherophorin the honeycomb of matrix compartments around the cells. Exercises: segment and track the spheroids (sim.get_label_image(), sim.get_colonies()), count somatic cells in a focus stack, measure swimming speed against temperature or the turning rate towards light.

**Devices:** SLM — Light pattern that attracts the spheroids (phototaxis); light from all sides does not steer | Temperature — Speed of swimming, spinning and growth (optimum about 32 C, nearly still below 8 C and above 38 C) | RotationStage — Turns every spheroid about the vertical image axis: the same animals seen from the side

**Parameters:** `n_somatic` (Number of somatic cells per spheroid (default 900)) · `n_gonidia` (Average number of daughters per spheroid (default 6)) · `colony_radius` (Radius of the central spheroid in um = world pixels (default 70)) · `swim_speed` (Swimming speed in um/s (default 8.0)) · `rotation_speed` (Spin about the swimming axis in rad/s (default 0.3))

## voronoi

*Confluent epithelial monolayer (MDCK-like, E-cadherin-mScarlet3, DAPI/Hoechst) — Phase-contrast + epifluorescence*

A living epithelial monolayer (MDCK-like). Cells of different size and age tile the dish along curved, fluctuating junctions, crawl, exchange neighbours, round up and divide, and are squeezed out and die where it gets crowded. Provides phase-contrast, DAPI nuclear, and E-cadherin membrane channels.

<p style="display:flex;gap:4px"><img src="gallery/frames/voronoi_01.png" width="24%"> <img src="gallery/frames/voronoi_02.png" width="24%"> <img src="gallery/frames/voronoi_03.png" width="24%"> <img src="gallery/frames/voronoi_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![OffAxisLED](https://img.shields.io/badge/OffAxisLED-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![STEDDepletion](https://img.shields.io/badge/STEDDepletion-DBC8FF)

**Experiment guide:** Start in phase-contrast at 10x and look for bright round cells: they are in mitosis. Center one, go to 20x or 40x and follow it through metaphase, anaphase and cleavage; the whole division takes about a minute. Switch to DAPI for the chromosomes and to membrane for the new junction. A cell that shrinks while its neighbours form a rosette is being extruded; its remains float off above the focal plane. Segment the nuclei (DAPI) or the cells (membrane) and compare with sim.get_label_image(). Perfusion 'Drug' removes calcium: the cadherin junctions open and cells round up, 'Wash' lets them close again. 'Drug_B' (nocodazole) traps cells in mitosis.

**Devices:** Temperature — 37°C is optimal; cooling slows crawling, growth and mitosis (Q10 ~ 2.6), 4°C nearly stops them; 42°C kills cells, which are extruded | Perfusion — 'Drug' (EGTA) removes calcium: E-cadherin junctions dissolve, cells contract and gaps open, reversible with 'Wash'/'Off'; 'Drug_B' (nocodazole) arrests cells in mitosis; 'Fix' fixes the sample for good; any flow carries floating debris away | Fluidics — 'drug_A' (EGTA) and 'drug_B' (nocodazole) act like the perfusion drugs after a dead-volume delay; 'wash' removes them; 'fix' fixes the sample for good | Electrode — Galvanotaxis: the whole sheet drifts towards the cathode

**Parameters:** `n_cells` (Number of cells the sheet is balanced at; fewer cells are larger (default 200)) · `jitter` (Heterogeneity of cell size and local density, 0-1 (default 0.7)) · `nucleus_fraction` (Relative size of the nuclei (default 0.3))

## wound_healing

*Epithelial monolayer (scratch-wound & SLM laser-ablation assay) — Phase-contrast + epifluorescence*

Simulates an epithelial scratch-wound and repeatable SLM laser-ablation healing assay in a sheet of soft, deformable cells. Wounded edges first recoil, then extend ruffling lamellipodia; leader cells pull their followers forward and new junctions form where fronts meet. Cells round up and divide throughout, and crowded ones are squeezed out. Projecting any non-zero mask on the SLM lyses the cells below it into drifting debris and opens a wound of arbitrary shape.

<p style="display:flex;gap:4px"><img src="gallery/frames/wound_healing_01.png" width="24%"> <img src="gallery/frames/wound_healing_02.png" width="24%"> <img src="gallery/frames/wound_healing_03.png" width="24%"> <img src="gallery/frames/wound_healing_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![DAPI](https://img.shields.io/badge/DAPI-ADD3FF) ![membrane](https://img.shields.io/badge/membrane-ADD3FF) ![SLM](https://img.shields.io/badge/SLM-DBC8FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Perfusion](https://img.shields.io/badge/Perfusion-DBC8FF) ![Electrode](https://img.shields.io/badge/Electrode-DBC8FF) ![Fluidics](https://img.shields.io/badge/Fluidics-DBC8FF) ![Reset](https://img.shields.io/badge/Reset-DBC8FF) ![Modality](https://img.shields.io/badge/Modality-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![SIMPattern](https://img.shields.io/badge/SIMPattern-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF)

**Experiment guide:** Simulates a dense epithelial monolayer supporting both classic vertical scratch-wound assays and closed-loop SLM laser micro-ablation. Start either pre-scratched (default wound_width=120) or confluent (wound_width=0 or confluent=True). To perform SLM laser ablation anywhere in the FOV (including repeatedly after an earlier wound has healed): build a 512x512 uint8 mask (nonzero = ablated region), call core.setSLMImage('SLM', mask) and core.displaySLMImage('SLM') (or sim.apply_slm_mask(mask)), then step and snap phase-contrast / DAPI / membrane frames to watch the edge recoil, spread and close the gap. sim.get_wound_area() returns the bare area in px^2. The rig starts at 37 C, where a default scratch closes within about 100 steps; at 20 C it takes three times as long. Grooves that the pipette tip left in the plastic can serve as landmarks. Use Electrode for galvanotaxis, Temperature to scale all rates, and Perfusion or Fluidics to modulate motility.

**Devices:** SLM — Laser micro-ablation: projecting a non-zero 512x512 uint8 mask via core.setSLMImage('SLM', mask) + core.displaySLMImage('SLM') cleanly ablates overlapping cells into transient lysed debris and opens a fresh micro-wound of any user-drawn shape (repeatable after closure). | Temperature — Higher temperature increases collective migration speed (Q10 ~ 2.0, optimal 37°C) | Perfusion — Drug mode stimulates migration (about 1.4x); Medium/Wash restores normal motility | Fluidics — drug_A stimulates (about 1.6x) and drug_B inhibits (about 0.6x) migration | Electrode — Applies directional electric field for galvanotaxis — cells migrate toward cathode

**Parameters:** `n_cells` (Initial monolayer cell count (default 180)) · `wound_width` (Initial vertical scratch width in pixels (default 120; set 0 for confluent start)) · `confluent` (If True, start with an intact confluent monolayer ready for SLM laser ablation (default False)) · `migration_speed` (Base collective migration speed (default 2.4))

## yeast

*Saccharomyces cerevisiae (budding yeast in microfluidic chemostat) — Phase-contrast + epifluorescence*

Living microcolonies of budding yeast (S. cerevisiae) growing on glass in a perfused chamber. Buds appear as a pimple, swell, receive their nucleus through the neck and separate from the mother; growing colonies push, tilt and squeeze their cells, and the medium stream carries loosely held cells away, so growth continues at a steady density. Wave-optical phase contrast with vacuoles, dancing granules and real focus behaviour, Calcofluor-White for cell wall and bud scars, and a cytosolic GFP reporter.

<p style="display:flex;gap:4px"><img src="gallery/frames/yeast_01.png" width="24%"> <img src="gallery/frames/yeast_02.png" width="24%"> <img src="gallery/frames/yeast_03.png" width="24%"> <img src="gallery/frames/yeast_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![phase-contrast](https://img.shields.io/badge/phase--contrast-ADD3FF) ![Calcofluor-White](https://img.shields.io/badge/Calcofluor--White-ADD3FF) ![GFP-reporter](https://img.shields.io/badge/GFP--reporter-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![DeformableMirror](https://img.shields.io/badge/DeformableMirror-DBC8FF) ![OffAxisLED](https://img.shields.io/badge/OffAxisLED-DBC8FF)

**Experiment guide:** Buds emerge and divide within the first seconds; one cycle takes about 15 s at 30°C and 30 s at the 20°C at which the rig starts. Phase-contrast (mode 0): follow a bud from pimple to daughter, watch vacuoles fuse and split, turn the focus knob to see halos invert, tell dead cells (grainy, no vacuole) from living ones. Calcofluor-White (mode 1): count bud scars to estimate how often a cell has divided, focus up to see scars face-on; dead cells fill with dye. GFP-reporter (mode 2): cytosol with a bright nucleus and dark vacuole, good for segmentation, tracking and single-cell intensity. Compare against the ground truth, which counts the attached cells. Try nocodazole or hydroxyurea (large-budded arrest, nucleus undivided at the neck), alpha_factor (unbudded cells grow mating projections), cold (<8°C, growth stops) and heat (>=42°C, cells die one after another).

**Devices:** Temperature — Cell-cycle rate peaks at 30°C (Q10=2.0 from 8-30°C) and drops above 37°C; <8°C growth and budding stop; >=42°C is lethal within seconds.

**Parameters:** `n_cells` (Initial cell count (default 200)) · `world_size` (World size in pixels (default 512)) · `division_time` (Mean division time at 30°C in time units (default 15.0)) · `chemostat_mode` (Medium stream that carries loose cells away (default True)) · `continuous` (Run continuous realtime chemostat mode (default True))

## zebrafish

*Zebrafish larva (Danio rerio, about 4 dpf) — Translucent brightfield (RGB) + epifluorescence*

A living zebrafish larva (Danio rerio, about 4 days old) on its side in clear agarose. Brightfield shows a real translucent animal: two-chambered heart with single blood cells streaming through it, gills, ear with its two stones, bubbly notochord, muscle blocks, gut with peristaltic waves, black-rimmed swim bladder, amber yolk and branched pigment cells. flk1:GFP labels every blood vessel from the brain web to the braided tail vein, myl7:mCherry the beating heart muscle. The larva gulps, turns its eyes, sculls with its pectoral fin and flicks its tail.

<p style="display:flex;gap:4px"><img src="gallery/frames/zebrafish_01.png" width="24%"> <img src="gallery/frames/zebrafish_02.png" width="24%"> <img src="gallery/frames/zebrafish_03.png" width="24%"> <img src="gallery/frames/zebrafish_04.png" width="24%"></p>

![continuous](https://img.shields.io/badge/continuous-AFE2BD) ![brightfield](https://img.shields.io/badge/brightfield-ADD3FF) ![flk1-GFP](https://img.shields.io/badge/flk1--GFP-ADD3FF) ![myl7-mCherry](https://img.shields.io/badge/myl7--mCherry-ADD3FF) ![Temperature](https://img.shields.io/badge/Temperature-DBC8FF) ![Anesthesia](https://img.shields.io/badge/Anesthesia-DBC8FF) ![RotationStage](https://img.shields.io/badge/RotationStage-DBC8FF) ![LightSheetY](https://img.shields.io/badge/LightSheetY-DBC8FF) ![LightSheetTiltX](https://img.shields.io/badge/LightSheetTiltX-DBC8FF) ![LightSheetTiltY](https://img.shields.io/badge/LightSheetTiltY-DBC8FF)

**Experiment guide:** Start at 10x: heart, blood flow and gulping mouth are all in view. Go to 40x on the heart and watch atrium and ventricle take turns, the ventricle wall thicken as it squeezes, and blood cells jump forward with every beat; a kymograph along the dorsal aorta shows the pulse as a staircase. Measure the heart rate (~150 bpm at 28°C) from the area of the ventricle in myl7-mCherry, or count blood cells per second in one intersegmental vessel. Focus up and down to separate the vessels of the near and the far side in flk1-GFP. Change Temperature (Q10=2.0 around 28°C; e.g. 15°C slows the heart ~2.5x, 37°C speeds it up ~1.9x) or add Tricaine (MS-222) anesthesia ('None'=100%, '0.01%'=50%, '0.02%'=20%, '0.04%'=5% heart rate; voluntary movements stop first, everything returns after washing out with 'None'). Changes take a few seconds to reach the animal. set_pericardial_edema() and set_isv_defects() give the classic toxicity phenotypes; get_heart_outlines() and get_blood_cells() return ground truth.

**Devices:** Temperature — Q10=2.0 for heart rate, blood flow and gut movement around 28°C (~150 bpm); the larva follows the bath within ~10 s, so cooling slows the heart smoothly and reversibly | Anesthesia — Tricaine (MS-222) in the bath: state 0 ('None') = 100% heart rate, state 1 ('0.01%') = 50%, state 2 ('0.02%') = 20%, state 3 ('0.04%') = 5% with a weak beat; swimming, eye and jaw movements disappear first; reversible within seconds after returning to 'None' | RotationStage — Rotates the larva in-plane around the centre of the field | LightSheetY — Translates optional light-sheet illumination plane along Y across the larva | LightSheetTiltX — Tilts light-sheet plane along X for multi-angle optical sectioning | LightSheetTiltY — Tilts light-sheet plane along Y for multi-angle optical sectioning

**Parameters:** `n_rbc` (Number of circulating red blood cells (default 900)) · `cardiac_freq` (Heart rate in Hz at 28°C (default 2.5 Hz = 150 bpm))
