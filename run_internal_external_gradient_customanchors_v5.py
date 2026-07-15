#!/usr/bin/env python3
from __future__ import annotations

# Pipeline overview:
# 1. Build the Cognitive Atlas internal-external semantic axis using the custom v5 anchor lists.
# 2. Select the extreme internal and external tails of that semantic ranking.
# 3. Match those selected terms to NeuroVault collection 1274 maps.
# 4. Parcellate each matched map to the 37 Schaefer DMN parcels and optionally z-score each map across parcels.
# 5. Average internal maps and external maps separately, then compute the parcelwise gradient as external minus internal.
# 6. Correlate that DMN parcelwise gradient with the original DMN HMM state-3 mean vector and save the outputs.

import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import requests
from nilearn import image
from nilearn.maskers import NiftiLabelsMasker
from scipy.stats import pearsonr, spearmanr

from build_internal_external_terms_cogatlas import (
    clean_text,
    fetch_concepts,
    save_term_scoring_outputs,
    score_terms_from_anchors,
)

BASE = Path('/Users/kennethshinozuka/Macintosh HD - Data/Users/kshinozuka/Documents/Stanford/HMM')
OUT_DIR = BASE / 'Results' / 'Neurosynth' / 'cogatlas_internal_external_terms_q10_customanchors_v5_col1274'
TMP_DIR = OUT_DIR / 'tmp_maps'
ATLAS_PATH = BASE / 'Data' / 'Schaefer2018_200Parcels_17Networks_order_FSLMNI152_1mm.nii.gz'
LABEL_CSV = BASE / 'Data' / 'schaefer2018_200parcels_17networks_order.csv'
STATE_MEANS_NPY = BASE / 'Results' / 'HMM_schaefer200_DMN_K2to10' / 'state_means_K5_unbounded.npy'
COLLECTION_ID = 1274
SELECTION_QUANTILE = 0.10
N_COMPONENTS = 100
RANDOM_STATE = 42
STATE_NUMBER = 3
STANDARDIZE_PER_MAP = True
TIMEOUT = 120

# These custom anchors are the 'reference points' for internal and external terms.
INTERNAL_ANCHORS = [
    'autobiographical memory',
    'self monitoring',
    'introspection',
    'interoception',
    'internalizing',
    'mental imagery',
    'imagination',
    'episodic memory',
]

EXTERNAL_ANCHORS = [
    'visual attention',
    'selective attention',
    'action perception',
    'motor control',
    'visual object recognition',
    'auditory perception',
    'response selection',
    'attention',
]

# Return the 37 DMN parcel indices and their accompanying metadata table.
def load_dmn_idx(label_csv: Path):
    lab = pd.read_csv(label_csv)
    dmn = lab[lab['network'].str.contains('Default', case=False, na=False)].sort_values('order')
    return dmn['order'].to_numpy(dtype=int) - 1, dmn

# Download all image metadata for one NeuroVault collection, following pagination.
def fetch_neurovault_collection(collection_id: int) -> pd.DataFrame:
    rows = []
    url = f'https://neurovault.org/api/collections/{collection_id}/images/?limit=200'
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        j = r.json()
        for it in j.get('results', []):
            rows.append({'id': it.get('id'), 'name': clean_text(it.get('name')), 'file': it.get('file')})
        url = j.get('next')
    df = pd.DataFrame(rows)
    # Remove suffixes so map names line up better with term names.
    df['base_name'] = df['name'].str.replace(r'\s+regparam[s]?$', '', regex=True)
    return df

# Parcellate a whole-brain map and return only the 37 DMN parcel values
def parcellate_map_to_dmn(map_file: Path, atlas_img, dmn_idx0: np.ndarray) -> np.ndarray:
    img = nib.load(str(map_file))
    atlas_res = image.resample_to_img(atlas_img, img, interpolation='nearest', force_resample=True)
    masker = NiftiLabelsMasker(labels_img=atlas_res, standardize=False, detrend=False)
    vals = masker.fit_transform(img).squeeze()
    return np.ravel(vals)[dmn_idx0]

# Z-score a single map across DMN parcels 
def zscore_1d(x: np.ndarray) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return (x - mu) / sd

# Stream a NeuroVault image to disk so large downloads do not sit in memory.
def download_file(url: str, dst: Path, timeout: int) -> None:
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        with dst.open('wb') as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: rebuild the semantic axis from Cognitive Atlas text, using the custom v5 anchors.
    # This now reuses the shared term-scoring pipeline rather than maintaining a local copy.
    df = fetch_concepts()
    out = score_terms_from_anchors(
        df,
        INTERNAL_ANCHORS,
        EXTERNAL_ANCHORS,
        random_state=RANDOM_STATE,
        n_components=N_COMPONENTS,
        selection_quantile=SELECTION_QUANTILE,
    )
    save_term_scoring_outputs(out, OUT_DIR)

    # Step 2: intersect the selected semantic tails with maps available in NeuroVault collection 1274.
    internal_set = set(out.loc[out['set_label'].eq('internal'), 'name'].map(clean_text).tolist())
    external_set = set(out.loc[out['set_label'].eq('external'), 'name'].map(clean_text).tolist())
    nv = fetch_neurovault_collection(COLLECTION_ID)
    nv_internal = nv[nv['base_name'].isin(internal_set)].copy()
    nv_external = nv[nv['base_name'].isin(external_set)].copy()
    use_df = pd.concat([nv_internal.assign(category='internal'), nv_external.assign(category='external')], ignore_index=True)

    # Load the full Schaefer atlas once, then precompute which atlas rows correspond to the
    # 37 DMN parcels. Every downloaded NeuroVault map is reduced onto this same DMN parcel index.
    atlas_img = nib.load(str(ATLAS_PATH))
    dmn_idx0, dmn_df = load_dmn_idx(LABEL_CSV)

    # rows will hold one successfully parcellated map per record; errors keeps the failures so the
    # final matched-map counts and any missing terms remain fully auditable.
    rows, errors = [], []
    for i, r in use_df.iterrows():
        # Pull the metadata needed for downloading the map itself.
        map_id = int(r['id'])
        name = str(r['base_name'])
        category = str(r['category'])
        url = str(r['file']).replace('http://', 'https://')

        # Cache each NeuroVault image temporarily on disk while it is being parcellated.
        # The file is deleted in the finally block so repeated reruns do not accumulate maps.
        tmp_path = TMP_DIR / f'nv_{map_id}.nii.gz'
        try:
            print(f'[{i+1}/{len(use_df)}] {category}: {name}')

            # Download the source map, resample the atlas into that map's space, and extract the
            # 37 DMN parcel values in the fixed Schaefer DMN order returned by load_dmn_idx().
            download_file(url, tmp_path, TIMEOUT)
            dmn_vals = parcellate_map_to_dmn(tmp_path, atlas_img, dmn_idx0)

            # Optionally z-score each map across the 37 DMN parcels before averaging maps together.
            # This makes the downstream gradient reflect relative parcel topography within a map
            # rather than absolute map magnitude differences across NeuroVault maps.
            if STANDARDIZE_PER_MAP:
                dmn_vals = zscore_1d(dmn_vals)

            # Store each parcellated map as one row with metadata plus one column per DMN parcel.
            # The dmn_01 ... dmn_37 columns are the values later averaged within internal/external sets.
            rec = {'id': map_id, 'name': name, 'category': category}
            for j, v in enumerate(dmn_vals, start=1):
                rec[f'dmn_{j:02d}'] = float(v)
            rows.append(rec)
        except Exception as e:
            # Keep a structured failure log so we can inspect maps that failed to download or parcel.
            errors.append({'id': map_id, 'name': name, 'category': category, 'error': str(e)})
        finally:
            # Always remove the temporary NIfTI once processing for this map is complete.
            if tmp_path.exists():
                tmp_path.unlink()

    vals_df = pd.DataFrame(rows)
    suffix = f'_col{COLLECTION_ID}_zscored'
    vals_df.to_csv(OUT_DIR / f'neurosynth_dmn_parcel_values_selected_terms{suffix}.csv', index=False)
    pd.DataFrame(errors).to_csv(OUT_DIR / f'neurosynth_download_parcellation_errors{suffix}.csv', index=False)

    # Step 3: average internal and external map topographies separately, then subtract.
    dmn_cols = [c for c in vals_df.columns if c.startswith('dmn_')]
    int_df = vals_df[vals_df['category'] == 'internal']
    ext_df = vals_df[vals_df['category'] == 'external']
    int_mean = int_df[dmn_cols].mean(axis=0).to_numpy()
    ext_mean = ext_df[dmn_cols].mean(axis=0).to_numpy()
    grad = ext_mean - int_mean

    grad_df = pd.DataFrame({'dmn_order': dmn_df['order'].to_numpy(dtype=int), 'network_label': dmn_df['network'].to_numpy(), 'internal_mean': int_mean, 'external_mean': ext_mean, 'internal_external_gradient': grad})
    grad_df.to_csv(OUT_DIR / f'neurosynth_internal_external_gradient_dmn{suffix}.csv', index=False)

    # Step 4: compare the parcelwise gradient to the requested original DMN HMM state mean.
    means = np.load(STATE_MEANS_NPY)
    state_vec = means[:, STATE_NUMBER - 1]
    r_p, p_p = pearsonr(state_vec, grad)
    r_s, p_s = spearmanr(state_vec, grad)
    proj = grad_df.copy(); proj['state_mean'] = state_vec
    proj.to_csv(OUT_DIR / f'state{STATE_NUMBER}_vs_neurosynth_gradient_by_parcel{suffix}.csv', index=False)

    # Scatter plot for visualizing parcelwise alignment between the HMM state and semantic gradient.
    plt.figure(figsize=(5.2, 4.6))
    plt.scatter(grad, state_vec, s=36, alpha=0.8)
    m, b = np.polyfit(grad, state_vec, 1)
    x = np.linspace(float(np.min(grad)), float(np.max(grad)), 200)
    plt.plot(x, m * x + b, linewidth=1.6)
    plt.xlabel('Internal -> External gradient (DMN parcels)')
    plt.ylabel(f'State {STATE_NUMBER} mean')
    plt.title(f'State {STATE_NUMBER} vs Neurosynth-derived gradient')
    plt.gcf().text(
        0.02,
        0.02,
        f'Pearson r={r_p:.3f}, p={p_p:.3g}\nSpearman rho={r_s:.3f}, p={p_s:.3g}',
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / f'state{STATE_NUMBER}_vs_neurosynth_gradient_scatter{suffix}.png', dpi=300)
    plt.close()

if __name__ == '__main__':
    main()
