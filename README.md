# ibogaine-DMN
Code related to "Dynamic Substates of the Default Mode Network Are Associated with Mystical Experiences and Clinical Outcomes after Magnesium-Ibogaine Treatment in Veterans with Traumatic Brain Injury" (Shinozuka, Olash, et al., 2026)

This repository builds an internal-to-external cognitive semantic axis from Cognitive Atlas concepts, maps the extreme ends of that axis to NeuroVault statistical maps, and tests whether the resulting default mode network (DMN) gradient aligns with an HMM state spatial pattern.

The analysis is implemented in two scripts:

- `build_internal_external_terms_cogatlas.py` builds and scores the Cognitive Atlas semantic axis, i.e., an axis of terms ranging from internally-oriented to externally-oriented cognitive processes. It can be run independently or imported by the end-to-end pipeline.
- `run_internal_external_gradient_customanchors_v5.py` runs the complete custom-anchor analysis, including term scoring along the semantic axis, matching of terms with brain activation maps stored in NeuroVault, Schaefer DMN parcellation of those maps, construction of a gradient of brain regions encoding external and internal terms, and comparison of this gradient with DMN substate 3 (see Figure 4 from the paper).
