# Changelog

## Unreleased

### Fixed
- `confident_contact_count(...)` and `Interface.confident_contacts(...)` now coerce string `direction` (`"ab"`, `"ba"`, `"min"`, `"mean"`, `"max"`) and `geometry` (`"interactome3d"`, `"representative_atom"`) arguments to their enum values and raise `ValueError` on unknown settings or `NaN` `pae_cutoff`. Previously `is`-identity checks caused string arguments such as `direction="ab"` or `geometry="representative_atom"` to fall through silently to `MEAN` and `INTERACTOME3D`, respectively, and `confident_contact_count` rejected generator `pairs`.

### Added
- Original-CCC reference validation (`scripts/validate_original_ccc.py`, `test/fixtures/original_ccc_reference.json`, and `test/test_original_ccc_reference.py`) against CCSB-DFCI's Interactome3D/`rosa` `contacts` binary and Lambourne *et al.*'s released `alphafold_multimer_utils.py` and `AlphaFold_confidence_YeRI.tsv` (`10.5281/zenodo.18601049`): exact residue-contact sets and CCC values across 60 deposited `YeRI` dimers (4,778 contacts), CCSB's `MVK_MVK` fixture, and all 49 bundled AF2 (relaxed and unrelaxed), AF3, AF3x, and Boltz-2 fixture interfaces.

## 1.4.5 - 2026-11-02

### Fixed
- Per-run CSV and PAE plot reuse no longer depend on the device number of the files. A shared filesystem such as BeeGFS reports another `st_dev` for the same file on each cluster node, so a recursive run on one node recomputed every table and redrew every plot certified on another. Size, mtime, ctime and inode still detect edits and replaced files. Manifests written by 1.4.4 are recomputed once, as after any software change.

### Changed
- Use MIT for original AlphaJudge code; third-party terms remain separate.
  Omit the package-wide license declaration pending review of CCP4-derived material.

## 1.4.4 - 2026-10-01

### Fixed
- Per-run CSV reuse now requires `interfaces.csv.meta.json`, matching scoring options, inputs, software/calibration, and CSV checksum. The default checks file size, mtime, ctime and file identity without reading input payloads; `--cache_validation content` hashes every input for strict validation. Metadata can miss same-size edits on filesystems with coarse or preserved timestamps. Old caches and incomplete scoring runs are recomputed; CSVs and manifests are published with atomic file replacement.
- Native AlphaFold-Multimer rankings with only `order` and `iptm+ptm` are accepted. Individual confidences and missing PAE JSON are recovered from result pickles, including gzip/xz; unavailable individual scores remain missing.
- Parser backend and selected structure are written to `backend` and `structure_file`. Calibration and report labels use the explicit backend, preventing Boltz filenames from selecting an AF2 ladder. Legacy CSV inference is retained.
- Corrupt JSON reports the actual file, PAE dimensions and values are checked before scoring, and unmappable Boltz PAE is rejected instead of trimmed. Failed models log tracebacks and cannot leave partially scored model rows or a reusable completed cache.
- AF2 structure choice is deterministic: exact preferred state, other state, model name, model directory, then ranked output; CIF precedes PDB within each category. `--af2_structure relaxed` is the default; `unrelaxed` reverses the first two choices. Legacy fallback matching respects model-name boundaries and sorts candidates. This can change scores when both coordinate sets exist: the old glob order was unspecified, and the frozen calibration predates per-row structure provenance, so its relaxed/unrelaxed selection cannot be reconstructed reliably. The existing calibration is retained, not represented as a uniformly relaxed or unrelaxed reference.
- PAE PNG requests and rendering failures no longer invalidate CSV scores. Missing, stale or failed plots can be regenerated on a cache hit without rerunning interface scoring or biophysical calculations.
- A missing AF3 full-confidence file now raises a file-not-found error even when the summary contains chain-pair minima. Existing minima-only files retain a distinct insufficient-PAE error; combined exports with actual full PAE remain supported.
- Filtered residues retain a full Bio.PDB hierarchy, so equal residue numbers on different chains have distinct identities. The existing pairwise pDockQ2 formula and coefficients are unchanged, with an IPSAE compatibility regression.
- Per-interface and aggregate ranking tables paginate without dropping rows, with repeated headers and sequential page numbers. Reports show the actual metascore feature count instead of implying that every row has all eleven features.
- Report imports preserve the caller's Matplotlib backend and figures; rendering restores plotting settings even on errors. Invalid `--aggregate_report` usage is rejected before scoring starts.
- CSVs record scoring cutoffs, a content-derived calibration ID, and the contributing metascore features/count. Reports disclose recalculation versus stored scores and flag custom or unknown cutoffs; custom settings retain the existing formulas and reference distributions, with percentiles labelled exploratory. The unsupported interface-area entry was removed from the percentile registry; raw area remains available.

### CSV additions

| Column | Meaning |
| --- | --- |
| `backend` | Prediction source: `af2`, `af3`, or `boltz2`. |
| `structure_file` | Selected structure path relative to the run directory. |
| `contact_thresh` | Residue contact cutoff in Å. |
| `pae_filter` | Maximum mean interface PAE accepted for a CSV row, in Å. |
| `ipsae_pae_cutoff` | PAE cutoff used by ipSAE, in Å. |
| `metascore_calibration` | Content-derived identifier of the frozen calibration. |
| `metascore_calibration_status` | Whether scoring cutoffs match the calibration defaults: `default`, `custom`, or `unknown`. |
| `metascore_features` | Semicolon-separated names of the features contributing to this row's metascore. |
| `metascore_feature_count` | Number of contributing features. |

Custom parsers should accept `parse_run(directory, *, options=ParseOptions())`, ignoring unused options; `cache_options` identifies which parser options affect scores.

## 1.4.3 - 2026-09-28

### Fixed
- **AF3 interface scores no longer use chain-pair minimum PAE when the confidence matrices carry extra tokens** (#30). AF3x crosslinkers, ligands and ions add tokens to `confidences.json`, so its token-by-token PAE no longer matched the number of scored residues, and AlphaJudge filled every residue pair of a chain pair with that block's minimum. On a 4G3Y B–C prediction with one DSSO crosslink this reported a mean B→C PAE of 5.8 Å where the prediction's own is 21.1 Å, inflating ipSAE, LIS and pDockQ2. PAE and contact probabilities are now aligned to the scored residues by token chain and residue identifiers, keeping both directions of every residue pair.
- Per-interface ipTM for AF3 is looked up by chain ID in the chain order of `chain_pair_iptm`, not by position among the scored chains. AF3x names each crosslinker ligand with the first unused chain letter, so a crosslinker can precede or sit between the proteins; on the same 4G3Y prediction (crosslinker chain A, proteins B and C) the B–C interface reported the crosslinker–B ipTM of 0.78 instead of 0.25. A `chain_pair_iptm` whose size does not match the chains is ignored with a warning, and global ipTM is used instead.
- **Boltz-2 PAE, pLDDT and pair ipTM are aligned to residues by token and chain.** Boltz-2 adds one token per ligand atom, and AlphaJudge kept the leading block of its PAE and pLDDT arrays and indexed `pair_chains_iptm` by position among the scored chains. Both were right only when every ligand chain came after the proteins; a ligand chain first or between them shifted every PAE entry and could report another chain pair's ipTM. The token layout is now rebuilt from the structure (one token per standard residue, one per atom otherwise) and pair ipTM is looked up by chain ID in structure order. A `pair_chains_iptm` whose size does not match the chains is ignored with a warning. Runs with ligands last, such as the bundled 6OGE prediction, are unchanged.
- Report fixes: an empty `model_used` no longer crashes the aggregate report (an invalid `**` glob on Python 3.10-3.12) and model names are matched literally when looking for PAE images; the per-interface table caption gives the actual number of metascore features (11, not 10); the aggregate cover's median is the true median for an even number of interfaces instead of the upper middle value; and appendix sections are numbered A.1, A.2, ... instead of `A.<model name>` cut to eight characters.
- The shared ProSurf result behind interface area, H-bonds, salt bridges and solvation energy was cached under each residue's ID and first-atom position. Every structure is loaded under the same ID, so another model of the same chain pair whose residues started at the same N atoms could reuse a stale result. The cache is now keyed on all atom identities and coordinates and holds four entries instead of up to 33 structures.
- AF3 runs: a missing, unparsable or non-finite `ranking_score` in `ranking_scores.csv` no longer scrambles the model order or outranks finite scores, so the best model is still picked correctly, with unscored models last. In a flat output layout, looking up `seed-1_sample-1` no longer picks up `seed-1_sample-10`'s structure. A run whose ranking file lists no models writes the usual explained empty CSV in `best` mode instead of failing with `IndexError`.
- **Interface solvation energy now matches PISA.** Per-atom solvent-accessible area was computed only for atoms with a partner-chain atom nearby, so sibling atoms of the same residue kept zero area and charged groups (Arg NE/NH1/NH2, His ND1/NE2, carboxylate O1/O2) could be typed charged in one state and neutral in the other. `interface_solv_en` was off by +0.02 to +1.09 kcal/mol on the six CCP4 references and now agrees to within 1e-4; buried area, H-bonds and salt bridges are unchanged. `interface_meta_score` moves slightly with it. The frozen solvation percentile ladder was built from the previous values; the shift is small next to its decile spacing (about 3 to 5 kcal/mol in the lower half).

### Added
- `global_confidence_scope` and `iptm_scope` columns in the per-interface score table. `global_confidence_scope` is `includes_excluded_tokens` when AF3's global confidences also cover tokens excluded from interface scoring, `scored_residues` when they do not, and `unknown` for AF2 and Boltz-2. `iptm_scope` says whether `iptm` is the chain-pair value or the global fallback.

### Changed
- AF3 models whose PAE cannot be mapped to residues are skipped with an explicit error instead of being scored with a substitute. This covers summary-only runs (`chain_pair_pae_min` without `confidences.json`), PAE matrices of the wrong shape without token identifiers (previously filled with 100 Å), and tokens that cannot be matched unambiguously to scored residues. A modified residue, which AF3 tokenizes per atom, is matched through the token of its CA (or C1') atom.
- For AF3 predictions whose global confidences include excluded tokens (AF3x crosslinkers, but also ligands and ions in plain AF3), `confidence_score` and a global-ipTM fallback are kept in the score table but left out of `interface_meta_score` and the report percentiles, because they no longer describe the scored residues alone. The metascore is the mean of the remaining percentiles, so it changes for such predictions relative to 1.4.2. Boltz-2 global confidences are not labelled and are used as before.
- Cached per-run CSVs without the two new columns are recomputed once, AF2 and Boltz-2 caches included.

### Removed
- Helpers that nothing called: `ParserManager.unregister`, `enable_only`, `set_precedence` and `list_parsers`; `confident_contacts.representative_atom_contact_pairs`; `biophysics.connolly.trim`; and the ignored `residue_names` argument of `biophysics.connolly.mds`. This is part of a simplification pass over scoring, parsing, report rendering and the biophysics ports that leaves scores, CSVs, reports and PAE images byte-identical on the bundled AF2, AF3, AF3x and Boltz-2 test runs.

## 1.4.2 - 2026-08-10

### Fixed
- Publishing a release now pushes a versioned Docker image. The CI workflow's `on:` block listed only `push` and `pull_request`, so the release-tagged build step could never run and Docker Hub carried only `:latest`. Images for the earlier 0.3.0 through 1.4.1 releases have been backfilled; those were built in August 2026, so they pair the tagged source with a contemporary dependency stack rather than the original one.

### Changed
- The Docker image builds against a pinned base image digest and a `docker/constraints.txt` lock file, so rebuilding a released tag resolves the same dependency stack instead of whatever is current at build time.
- Runtime dependencies gain upper bounds (`biopython<2`, `numpy<3`, `scipy<2`, `matplotlib<4`) to guard against future breaking majors. No lower bounds were added, as older versions are untested.

## 1.4.1 - 2026-08-07

### Fixed
- Cached per-run CSVs are now reused only when their headers contain the current required fields. Normal and summary runs automatically recompute 1.3.0 or pre-release caches missing `interface_ccc` or `interface_expected_contacts`, so the documented 1.4 output schema no longer depends on knowing to pass `--force_recompute`.
- Corrected the 1.4.0 CCC early-retrieval numbers below, which accidentally retained the superseded 250-per-cell pilot values. On the completed full raw-model pass, AF2 directional CCC versus top-ten contact probability is 0.447 versus 0.408 normalized partial AUC over the first 1% of controls; the macro-AUROCs are 0.822 versus 0.863.

## 1.4.0 - 2026-08-07

### Added
- **Confident contact count (CCC).** Counts inter-chain residue pairs that are both in physical contact and confidently placed relative to one another (predicted aligned error below a cutoff, 4 Å by default). Introduced by Lambourne et al. as a screening statistic and reported there to beat the usual confidence scores at low false-positive rates — which our completed full raw-model benchmark reproduces on AlphaFold2, where CCC leads contact probability on early retrieval (normalised partial AUC over the first 1% of controls, 0.447 versus 0.408) while losing clearly on global macro-AUROC (0.822 versus 0.863). On AlphaFold3 contact probability wins both. CCC is therefore a specialist score for screens whose priority is the first few candidates, not a replacement default.
- `Interface.confident_contacts(...)` and the `Interface.ccc` convenience property, plus `alphajudge.confident_contacts` for the standalone pieces.
- `interface_expected_contacts` is now written to the per-interface score table, completing the contact-probability output contract documented in 1.3.0.

### Changed
- **The report's AlphaFold panel now shows one row per construction, not one per published score.** `interface_LIS` and `interface_pDockQ2` were dropped from the slider panel: with `interface_ipSAE` and `average_interface_pae` already there, five of the six rows were summaries of the same predicted-aligned-error matrix (ipSAE and LIS correlate at ρ ≈ 0.9 on the benchmark), so the panel implied more independent evidence than it carried. The panel is now contact probability (distogram), CCC (PAE gated by contact geometry), ipSAE (interface-restricted PAE), ipTM (AlphaFold's own global number) and average interface PAE (the raw error the others are built from). Both dropped scores are still computed and still written to the score table; only the report layout changed.
- `interface_ccc` is written to the per-interface score table.
- The CCC report row is calibrated against frozen positive-reference deciles from the full non-downsampled benchmark (12,160 pooled interface-present rows with parsed CCC values; 6,034 AF2 and 6,126 AF3). A slider row whose feature has no frozen benchmark ladder is now **omitted** rather than raising `KeyError`; CCC now has pooled and backend-specific ladders and is therefore shown automatically.
- The manual decile-freezing helper accepts the separate raw CCC extraction through `--ccc-csv` and can emit pooled, AF2 or AF3 ladders with `--backend-filter`, making all three frozen CCC calibrations reproducible.

### Not changed, and why
- **`interface_meta_score` keeps its eleven-feature basis.** A reduced basis with one representative per construction (contact probability, ipSAE, ipTM, shape complementarity, hydrogen bonds, solvation energy) was measured against it on the full 12,315-pair benchmark and is indistinguishable: AUROC 0.8332 / 0.8287 for the reduced basis against 0.8312 / 0.8320 for the current one (AF2 / AF3). Changing it would invalidate every previously reported meta-score value for no measurable gain. The more useful observation is that **neither aggregate beats the best single score** — contact probability alone reaches 0.8333 / 0.8428 — so the meta-score is best read as a convenience summary of the panel rather than as the recommended ranking column.

### Notes on conventions
Two choices have to be fixed for the count to be reproducible, and both are explicit rather than hard-coded:
- **Contact geometry.** `INTERACTOME3D` (default) follows Mosca et al.'s Interactome3D definition, which Lambourne et al. adopt. That definition lists four rules — disulfides (Cys S–S ≤ 2.56 Å), hydrogen bonds (N–O ≤ 3.5 Å), salt bridges (N–O ≤ 5.5 Å) and van der Waals contacts (C–C ≤ 5.0 Å) — but the hydrogen-bond rule is strictly subsumed by the salt-bridge rule, so three tests decide membership. Each residue pair is counted once. `REPRESENTATIVE_ATOM` instead reuses AlphaJudge's own contact definition (CB, or CA for Gly, within `contact_thresh`) so CCC, `contact_pairs` and cLIS share one pair set.
- **PAE boundary and direction.** The comparison is `PAE < cutoff`, matching the authors' released code; `inclusive=True` gives `<=`. `ab` scores each pair once in the chain1 → chain2 direction; `ba`/`min`/`mean`/`max` are available to audit the asymmetry.

**Verification.** Checked against the publication (Nat. Commun. 17:4894) and the authors' released analysis code. The geometry matches Interactome3D as cited there. On the boundary the publication contradicts itself — its main text twice says `PAE ≤ 4 Å`, its Methods heading says `PAE < 4 Å` — and the released code settles it: the column carrying the count is named `n_contacts_PAE_lt_4A`. Strict is therefore the default. The PAE **direction** is the one convention the published material does not fix; the paper refers to "the" PAE of a contact without saying which entry of the asymmetric matrix, so `ab` is our choice and is documented as such. Against this project's own prior implementation the port is exact: identical contact-pair sets and identical counts across all five direction variants on 60 real benchmark predictions (60/60).

## 1.3.0 - 2026-07-29

### Added
- **Interface contact-probability scores.** AlphaFold's own estimate that two residues are in contact, taken from the predicted distance distribution — AlphaFold3's native `contact_probs`, and for AlphaFold2 by softmaxing the distogram logits and summing the mass below a contact threshold. Emits `interface_contact_prob_max`, `interface_contact_prob_top10_mean`, `interface_expected_contacts` and `interface_contact_prob_source` per interface. Requires the run to retain its distance distributions (AF3 `*_distogram.npz`, or AF2 result pickles written without pruning); when they are absent the columns are simply empty.
- On a 12,315-pair four-organism benchmark this is **the strongest single score on AlphaFold3** (AUROC 0.842 versus 0.816 for ipSAE and 0.833 for the ten-feature meta-score), and the relationship is one-directional: contact probability adds +0.024 AUROC on top of ipSAE while ipSAE adds nothing back. On AlphaFold2 — where the quantity is reconstructed from the distogram rather than read from a trained head — the gain is small and organism-inconsistent, so ipSAE/LIS remain the AF2 recommendation.

### Changed
- **`AF2_DISTOGRAM_CONTACT_CUTOFF` is now 8 Å (was 12 Å), with an upper-bound bin convention.** The contact threshold was swept from 4 to 20 Å in 2 Å steps on the benchmark: discrimination peaks at 6–8 Å for both AlphaFold versions and decays only gently out to 20 Å. The previous 12 Å lower-bound setting scores ~0.005 AUROC lower on AF2. `interface_contact_prob_source` accordingly reports `af2_distogram_le_8A` rather than `af2_distogram_lb_lt_12A`.
- **`interface_meta_score` now averages eleven features, adding `interface_contact_prob_top10_mean`** (deciles frozen on the benchmark's positives, as for the other features). Only one of the two contact-probability variants is included — `max` and `top10_mean` correlate at ρ = 0.997, so including both would merely double-weight one signal. **This shifts absolute meta-score values** (mean +0.010 on AF2 rows, −0.005 on AF3, max 0.053), so meta-score readings and decile labels are not directly comparable with 1.2.0; per-feature scores and within-run rankings are unaffected. Runs without contact probabilities fall back to the previous ten-feature mean via the existing missing-feature rule.

## 1.2.0 - 2026-06-15

### Added
- iLIS interface score (AFM-LIS; Kim et al., github.com/flyark/AFM-LIS): the geometric mean `iLIS = sqrt(LIS * cLIS)`, where `cLIS` is the LIS PAE transform averaged only over residue pairs in direct contact (CB-else-CA within `contact_thresh`, default 8 Å). Adds `Interface.clis()`/`ilis()` and emits `interface_cLIS` / `interface_iLIS` next to `interface_LIS` in the per-run CSV. Validated against the official AFM-LIS `lis.py` (agreement to 4 decimal places).

### Changed
- Percentile sliders and meta-score are now calibrated on **positive (interacting) benchmark pairs only** (3,878 AF2/AF3 positive rows) instead of the full decoy-padded population, so predictions are ranked against the distribution of real interfaces. Per-feature AUROC is unchanged (monotonic transform); production `interface_meta_score` AUROC on the balanced benchmark is 0.878. Use `scripts/freeze_metascore_quantiles.py --label-filter positive|negative|all` to reproduce the deciles (`all` reproduces the prior scale bit-for-bit).
- Removed the black poly-line connecting per-group slider markers in the report; each metric still shows its percentile marker, and the Meta marker is recomputed from the current calibration so it stays consistent with the recalibrated sliders.

## 1.1.0 - 2026-06-03

### Added
- RCSB/wwPDB-style PDF validation report. The `--report` flag writes a per-run `report.pdf` next to `interfaces.csv`, with per-interface slider pages, a per-interface table for multimers, an AFDB-style PAE panel, and a complex-level evidence section.
- `--aggregate_report PDF`: a multi-page cohort validation PDF built from the `--summary` CSV — meta-score histogram, top-N interfaces table, one slider page per interface ranked by meta-score, and a "Per-complex evidence" section (top-N capped by distinct complex).
- Interface meta-score module used to rank and summarise interfaces in the reports.

### Changed
- The interface meta-score (and report) now use `interface_hb` (interface hydrogen bonds) instead of `interface_area`.
- Refreshed `BENCHMARK_QUANTILES` to the canonical `final_sync_20260523` benchmark table; percentile/meta-score outputs change accordingly.
- Report visuals now follow wwPDB/RCSB conventions more closely (AlphaJudge branding, AFDB-style PAE PNG, grouped slider polylines, cleaner headers/footers).

### Fixed
- `--aggregate_report` now guards against a stale summary CSV instead of emitting an inconsistent report.

## 1.0.2 - 2026-05-20

- Added official DeepMind AF3 layout and Boltz-2 parser support; custom parser subclasses should implement `BaseParser.detect` as `detect(d: Path) -> bool` because it is now a static method.
- Unknown or missing AF3 confidence schemas now raise an error instead of fabricating default PAE values.
