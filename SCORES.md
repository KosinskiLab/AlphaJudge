# AlphaJudge scores

AlphaJudge writes one row per interface (chain pair) and model to `interfaces.csv`. Its scores
fall into three families. **Confidence scores** are read from the predictor output (ipTM, pTM,
ranking score) or computed from its pairwise tensors (PAE, pLDDT, distogram contact probabilities).
**Biophysical and evolutionary descriptors** are computed from the 3D coordinates, optional monomer
MSAs, and optional external structural tools (`rate4site`, `foldseek`, `voronota-js` + VoroIF-GNN-v2).
**Composite metascores** (`interface_meta_score` v2 and `interface_meta_score_v4` / `interface_meta_score_v4_gbdt` v4)
combine active features across predictor regimes.

The table below gives the definition AlphaJudge uses for every score, the CSV column that holds
it, and whether higher or lower values support an interaction. 

## Conventions

- **Contacts.** Two residues of different chains are in contact when their representative atoms
  (Cβ, or Cα when there is no Cβ; C1′ for nucleic acids) are within `--contact_thresh` (default 8 Å). A chain pair with
  at least one contact is an interface.
- **PAE directions.** PAE is not symmetric. Unless stated otherwise, both directions of each
  residue pair are used.
- **Cutoffs.** `--ipsae_pae_cutoff` (default 10 Å) applies to ipSAE only. Metascore percentiles
  and posteriors are calibrated at the defaults (`--contact_thresh 8`, `--pae_filter 100`,
  `--ipsae_pae_cutoff 10`); other settings are flagged in `metascore_calibration_status`.
- **Missing optional inputs.** Columns whose inputs are absent (distograms on Boltz-2, monomer MSAs
  when none are present in the run directory or `--msa-dir`, or optional external binaries when not
  invoked) are recorded as `NaN`.
- **Better.** "Higher" or "Lower" states which direction indicates stronger support for an
  interaction. "—" marks columns that are reported as covariates rather than standalone scores.

## Score definitions

| Score | CSV column | Computed from | Definition | Better |
|---|---|---|---|---|
| **Confidence scores** | | | | |
| Contact probability (top-ten mean) [1, 2] | `interface_contact_prob_top10_mean` | AF2: 64-bin distogram; AF3: native `contact_probs` matrix or `distogram.npz` | Mean of the ten largest predicted interchain probabilities of a distance below 8 Å (all values if fewer than ten). AF2: softmax-normalized distogram, summing the bins whose upper boundary is below 8 Å; requires the `distogram` key in the result pickles. AF3: native matrix, each entry averaged with its transpose | Higher |
| Contact probability (maximum) | `interface_contact_prob_max` | As above | Largest single interchain probability of a distance below 8 Å | Higher |
| Expected contacts | `interface_expected_contacts` | As above | Sum of all interchain contact probabilities | — |
| Distogram-gated ActifpTM [18] | `interface_actifptm_pgated` | PAE and `< 8 Å` contact probabilities | Peak-contact-probability-gated Actual Interface pTM: interchain pairwise expected TM values `1 / [1 + (PAE / d0(L_AB))^2]` weighted row-wise by symmetrized `< 8 Å` contact probability, maximized across interface residues and multiplied by `max P(d < 8 Å)` (`NaN` when contact probabilities are absent) | Higher |
| Biophysical-prior contact probability | `interface_bayesian_prior_cp` | 64-bin distogram shells (or 2D `contact_probs`) and residue types | Mean of the ten largest Bayesian posterior contact probabilities after updating multi-shell (`≤ 4.85 Å`, `4.85–8.0 Å`, `8.0–10.15 Å`) or `< 8 Å` distogram probabilities with fixed parameter-free amino-acid-pair electrostatic, disulfide and hydrophobic log-odds priors (`NaN` when contact probabilities are absent) | Higher |
| Empirical-Bayes typed contact probability | `interface_naive_bayes_top10_cp` | `< 8 Å` contact probabilities and residue types | Mean of the ten largest posterior contact probabilities over the top-64 candidate interchain residue pairs updated by frozen 210-amino-acid-pair hierarchical Empirical-Bayes log-likelihood ratios (`NaN` when contact probabilities are absent) | Higher |
| LIS [3] | `interface_LIS` | PAE | Mean of (12 − PAE)/12 over all interchain residue pairs with PAE below 12 Å, computed for each chain direction and averaged | Higher |
| cLIS [4] | `interface_cLIS` | PAE and contacts | LIS restricted to interchain contacts | Higher |
| iLIS [4] | `interface_iLIS` | PAE and contacts | Geometric mean of LIS and cLIS, √(LIS × cLIS) | Higher |
| ipSAE [5, 6] | `interface_ipSAE` | PAE | Follows the reference software. Interchain residue pairs with PAE below `--ipsae_pae_cutoff` enter a residue-specific *d*₀ normalization; the score is maximized over each residue's qualifying partners in each chain direction, and the larger of the two directional values is reported. No distance cutoff enters the score | Higher |
| pDockQ2 [7] | `interface_pDockQ2` | PAE and pLDDT | *L*/[1 + exp(−*k*(*x* − *x*₀))] + *b*, where *x* is the mean interface pLDDT multiplied by the mean of 1/[1 + (PAE/10 Å)²] over the contacts, with *L* = 1.31, *x*₀ = 84.733, *k* = 0.075, *b* = 0.005; the larger of the two PAE directions is reported | Higher |
| ipTM [8, 9] | `iptm` | Predicted aligned-error distribution | Predicted fold accuracy of the interface, as output by AlphaFold. AF3 and Boltz-2: per chain pair; AF2: the model's global ipTM (`iptm_scope` records which) | Higher |
| Model confidence [8, 9] | `confidence_score` | Each predictor's own ranking score | AF2-Multimer: 0.8 ipTM + 0.2 pTM; AF3: `ranking_score`; Boltz-2: `confidence_score` | Higher |
| 0.8 ipTM + 0.2 pTM | `iptm_ptm` | ipTM and pTM | The AlphaFold-Multimer ranking combination, computed for every backend | Higher |
| pTM | `ptm` | Predicted aligned-error distribution | Predicted TM-score of the whole model, as output by AlphaFold | — |
| Average interface PAE [8, 10] | `average_interface_pae` | PAE | Mean PAE over the contacts, both directions | Lower |
| Average interface pLDDT | `interface_average_plddt` | pLDDT | Mean pLDDT of the interface residues of both chains | — |
| pDockQ / mpDockQ [11, 12] | `pDockQ/mpDockQ` | Interface pLDDT and contacts | One value per model. Two chains: pDockQ, *L*/[1 + exp(−*k*(*x* − *x*₀))] + *b*, where *x* is the mean interface pLDDT multiplied by log₁₀ of the number of contacts, with the corrected constants *L* = 0.724, *x*₀ = 152.611, *k* = 0.052, *b* = 0.018. More than two chains: mpDockQ, with *x* the mean interface pLDDT over all interfaces multiplied by log₁₀(total contacts + 1), and *L* = 0.728, *x*₀ = 309.375, *k* = 0.098, *b* = 0.262 | Higher |
| Interface score | `interface_score` | Interface pLDDT and contacts | Mean interface pLDDT × log₁₀(number of contacts). This is the *x* of pDockQ, and pDockQ increases monotonically with it | Higher |
| Confident-contact count (CCC) [13, 14] | `interface_ccc` | PAE and atom contacts | Number of interchain residue pairs in atomic contact under any of the Interactome3D rules (Cys S–S ≤ 2.56 Å, N–O ≤ 3.5 Å for a hydrogen bond, N–O ≤ 5.5 Å for a salt bridge, C–C ≤ 5.0 Å) whose chain-1-to-chain-2 PAE entry is strictly below 4 Å, matching the authors' released `alphafold_multimer_utils.py` loader and validated against CCSB's Interactome3D/`rosa` `contacts` tool and `YeRI` reference outputs; each residue pair is counted once. Other contact, direction and boundary (`inclusive=True` for `PAE ≤ 4 Å`) conventions are available through `Interface.confident_contacts(...)` | Higher |
| **Biophysical and evolutionary descriptors** | | | | |
| Shape complementarity [15] | `interface_sc` | Molecular (Connolly) surface | Complementarity of the two molecular surfaces (Lawrence–Colman definition) with 20 Å interface-shell pre-cropping (`--sc-backend scasa` built-in default, or `--sc-backend ccp4` external CCP4 `sc` cropped below 13,500 heavy atoms) | Higher |
| Buried area [16, 17] | `interface_area` | Solvent-accessible surface area | Interface size (Å²) | Higher |
| Solvation energy [16, 17] | `interface_solv_en` | Solvent-accessible surface area × atomic solvation parameters | Solvation energy gain on forming the interface (kcal/mol), a measure of hydrophobic burial | Lower |
| Hydrogen bonds [16, 17] | `interface_hb` | Donor and acceptor geometry | Interchain hydrogen bonds, PISA-style: donor–acceptor distance 2.0–3.9 Å with CCP4 donor and acceptor types and a 90° angle limit; pairs counted as salt bridges are excluded | Higher |
| Salt bridges [16, 17] | `interface_sb` | Charged-atom geometry | Interchain ionic contacts, PISA-style: a Lys, Arg or His side-chain nitrogen (or N-terminal N) 2.0–4.0 Å from an Asp or Glu side-chain oxygen (or C-terminal O) | Higher |
| Disulfide bonds [16, 17] | `interface_ss` | Cysteine SG–SG distance | Putative interchain disulfides, counted at an SG–SG distance ≤ 2.3 Å | — |
| Number of contacts | `interface_contact_pairs` | Representative-atom distance | Unique interchain residue pairs in contact | Higher |
| Number of interface residues | `interface_num_intf_residues` | Representative-atom distance | Residues in at least one interchain contact | — |
| Fractions of polar, hydrophobic and charged interface residues | `interface_polar`, `interface_hydrophobic`, `interface_charged` | Residue types | Fraction of the interface residues in each class | — |
| Henikoff JSD evolutionary conservation [19, 20] | `interface_henikoff_jsd_score` | 3D coordinates and monomer MSAs | Pure-NumPy Henikoff-weighted Jensen–Shannon divergence and BLOSUM62 self-conservation surface Z-score combining top-10 interchain `Cβ ≤ 8 Å` pair conservation with core-minus-rim O-Ring contrast, shrunk by `N_eff,min / (N_eff,min + 20)` (`NaN` when monomer MSAs are absent) | Higher |
| Rate4Site ConSurf evolutionary conservation [21, 22] | `interface_consurf_evo_score` | 3D coordinates, monomer MSAs and optional `rate4site` | Regime-switched phylogenetic Empirical Bayes conservation combining 3D core-minus-rim and `≤ 4 Å` heavy-atom co-conservation on globular interfaces with 1D flanking-window motif contrast on low-packing/disordered interfaces (`NaN` when `rate4site` or MSAs are absent) | Higher |
| Minimum monomer MSA depth | `interface_neff_min` | Monomer MSAs | Smaller of the two chains' median Henikoff effective sequence counts (`NaN` when MSAs are absent) | — |
| Foldseek-Multimer remote co-TM [23] | `interface_foldseek_remote_cotm` | 3D coordinates and optional `--foldseek-pdb-db` | Rigid-body second-chain co-superposition excess weighted by `prob_A × prob_B × ln(1 + min(bits_A, bits_B))` across remote experimental PDB multimer hits with sequence identity `≤ 0.25` on both chains (`NaN` unless `--foldseek-pdb-db` is supplied) | Higher |
| VoroIF-GNN-v2 focal top-30 pCAD [24] | `interface_voroif_top30_pcad` | 3D coordinates and optional `alphajudge[voroif]` | Mean of the top-30 Voronoi inter-chain contact accuracy probabilities predicted by the 6-model VoroIF-GNN-v2 GATv2 ensemble, zero-padded below 30 contacts (`NaN` unless `--with-voroif` or `--voroif-mode auto` is active) | Higher |
| **Composite** | | | | |
| Metascore (v2) | `interface_meta_score` | Eleven core AlphaJudge scores | Components: contact probability (top-ten mean), LIS, ipSAE, pDockQ2, ipTM, model confidence, average interface PAE, pDockQ/mpDockQ, shape complementarity, hydrogen bonds and solvation energy. Mapped across 27 frozen negative-pair quantiles onto `[0, 1]` Fisher negative-tail surprise `-ln(FPR_neg) / -ln(0.0002)` and combined with backend- and regime-specific non-negative L2 logistic weights | Higher |
| Metascore posterior (v2) | `interface_meta_posterior` | `interface_meta_score` and `--metascore_prior` | Bayes-calibrated interaction probability at prior prevalence `--metascore_prior` (default `0.01`) for the row's active v2 feature set | Higher |
| Metascore v4 (Fisher) | `interface_meta_score_v4` | Pruned MIT-clean v4 feature set (`with_cp`, `without_cp`, `coord_only`) | Extends Fisher negative-tail scoring with CV-pruned v4 signals (`interface_actifptm_pgated`, `interface_naive_bayes_top10_cp`, `interface_consurf_evo_score` with automatic `interface_henikoff_jsd_score` fallback, and optional `interface_foldseek_remote_cotm` / `interface_voroif_top30_pcad` when present); active regime recorded in `metascore_v4_regime` | Higher |
| Metascore v4 posterior | `interface_meta_posterior_v4` | `interface_meta_score_v4` and `--metascore_prior` | Bayes-calibrated interaction probability at prior prevalence `--metascore_prior` across the active v4 feature subset (`NaN` under custom scoring cutoffs) | Higher |
| Metascore v4 (Monotonic GBDT) | `interface_meta_score_v4_gbdt` | Pruned MIT-clean v4 feature set and `ln(1 + interface_neff_min)` | Pure-Python/NumPy evaluation of static-JSON exported monotonic gradient-boosted decision trees (`max_depth=3`, `+1` monotonicity on all oriented score features, zero `scikit-learn` runtime dependency), paired with prevalence posterior `interface_meta_posterior_v4_gbdt` | Higher |

## References

1. Humphreys, I. R. *et al.* Computed structures of core eukaryotic protein complexes.
   *Science* **374**, eabm4805 (2021). https://doi.org/10.1126/science.abm4805
2. Google DeepMind. AlphaFold 3 output documentation, release v3.0.2 (2024).
   https://github.com/google-deepmind/alphafold3/blob/v3.0.2/docs/output.md
3. Kim, A.-R. *et al.* Enhanced protein–protein interaction discovery via AlphaFold-Multimer.
   *bioRxiv* (2024). https://doi.org/10.1101/2024.02.19.580970
4. Kim, A.-R. *et al.* FlyPredictome: a structural atlas of predicted protein–protein interactions
   in *Drosophila*. *bioRxiv* (2026). https://doi.org/10.64898/2026.04.14.718529
5. Dunbrack, R. L. Rēs ipSAE loquuntur: what's wrong with AlphaFold's ipTM score and how to fix
   it. *bioRxiv* (2025). https://doi.org/10.1101/2025.02.10.637595
6. Dunbrack, R. L. IPSAE: software for scoring interprotein interactions in AlphaFold2 and
   AlphaFold3 predicted structures (2025). https://github.com/DunbrackLab/IPSAE
7. Zhu, W., Shenoy, A., Kundrotas, P. & Elofsson, A. Evaluation of AlphaFold-Multimer prediction
   on multi-chain protein complexes. *Bioinformatics* **39**, btad424 (2023).
   https://doi.org/10.1093/bioinformatics/btad424
8. Evans, R. *et al.* Protein complex prediction with AlphaFold-Multimer. *bioRxiv* (2022).
   https://doi.org/10.1101/2021.10.04.463034
9. Abramson, J. *et al.* Accurate structure prediction of biomolecular interactions with
   AlphaFold 3. *Nature* **630**, 493–500 (2024). https://doi.org/10.1038/s41586-024-07487-w
10. Jumper, J. *et al.* Highly accurate protein structure prediction with AlphaFold. *Nature*
    **596**, 583–589 (2021). https://doi.org/10.1038/s41586-021-03819-2
11. Bryant, P., Pozzati, G. & Elofsson, A. Improved prediction of protein–protein interactions
    using AlphaFold2. *Nat. Commun.* **13**, 1265 (2022); Author Correction, *Nat. Commun.*
    **13**, 1694 (2022). https://doi.org/10.1038/s41467-022-28865-w,
    https://doi.org/10.1038/s41467-022-29480-5
12. Bryant, P. *et al.* Predicting the structure of large protein complexes using AlphaFold and
    Monte Carlo tree search. *Nat. Commun.* **13**, 6028 (2022).
    https://doi.org/10.1038/s41467-022-33729-4
13. Lambourne, L. *et al.* Experimental assessment of AI-based interactome mapping.
    *Nat. Commun.* **17**, 4894 (2026). https://doi.org/10.1038/s41467-026-70942-x
14. Mosca, R., Céol, A. & Aloy, P. Interactome3D: adding structural details to protein networks.
    *Nat. Methods* **10**, 47–53 (2013). https://doi.org/10.1038/nmeth.2289
15. Lawrence, M. C. & Colman, P. M. Shape complementarity at protein/protein interfaces.
    *J. Mol. Biol.* **234**, 946–950 (1993). https://doi.org/10.1006/jmbi.1993.1648
16. Krissinel, E. & Henrick, K. Inference of macromolecular assemblies from crystalline state.
    *J. Mol. Biol.* **372**, 774–797 (2007). https://doi.org/10.1016/j.jmb.2007.05.022
17. Agirre, J. *et al.* The CCP4 suite: integrative software for macromolecular crystallography.
    *Acta Cryst. D* **79**, 449–461 (2023). https://doi.org/10.1107/S2059798323003595
18. Varga, J. K., Ovchinnikov, S. & Schueler-Furman, O. ActifpTM: actual interface pTM for
    improved protein–peptide and flexible complex scoring. *Bioinformatics* **41**, btaf107 (2025).
    https://doi.org/10.1093/bioinformatics/btaf107
19. Henikoff, S. & Henikoff, J. G. Position-based sequence weights. *J. Mol. Biol.* **243**,
    574–578 (1994). https://doi.org/10.1016/0022-2836(94)90032-9
20. Capra, J. A. & Singh, M. Predicting functionally important residues from sequence
    conservation. *Bioinformatics* **23**, 1875–1882 (2007).
    https://doi.org/10.1093/bioinformatics/btm270
21. Mayrose, I., Graur, D., Ben-Tal, N. & Pupko, T. Comparison of site-specific rate-inference
    methods for protein sequences: empirical Bayesian methods are superior. *Mol. Biol. Evol.*
    **21**, 1781–1791 (2004). https://doi.org/10.1093/molbev/msh194
22. Ashkenazy, H. *et al.* ConSurf 2016: an improved methodology to estimate and visualize
    evolutionary conservation in macromolecules. *Nucleic Acids Res.* **44**, W344–W350 (2016).
    https://doi.org/10.1093/nar/gkw408
23. Kim, W. *et al.* Rapid and sensitive protein complex alignment with Foldseek-Multimer.
    *Nat. Methods* **22**, 469–472 (2025). https://doi.org/10.1038/s41592-025-02593-7
24. Olechnovič, K. & Venclovas, Č. VoroIF-GNN: Voronoi tessellation-derived protein–protein
    interface assessment using a graph neural network. *Proteins* **91**, 1879–1888 (2023).
    https://doi.org/10.1002/prot.26554
