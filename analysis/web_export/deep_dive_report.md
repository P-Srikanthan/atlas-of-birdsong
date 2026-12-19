# Atlas of Birdsong v4 — Deep-Dive Analysis Report

## 1. Data

The data covers 8,812 bird species (out of 11,167 global species in the Clements/eBird checklist, representing the 78.9% with available CC-BY recordings passing quality filters) across 45 orders, 245 families, and 2,141 genera, built from Xeno-Canto API v3 (CC-BY). For each species, I extracted up to three song recordings and three call recordings using the following filters:

- Excluded recordings lower than grade C.
- Remaining recordings followed a four-tier hierarchy:
  - Tier 1: solo recordings with no documented background species (`also == []`) and top quality ratings (solo A/B)
  - Tier 2: non-solo A/B with fewest background species
  - Tier 3: solo C
  - Tier 4: non-solo C

This yielded an initial total of 22,722 songs and 24,270 calls out of 46,992 clips (96.31% solo; 37,759 grade A, 7,985 grade B, 1,248 grade C), which after embedding-stage outlier trimming (detailed in Section 2) forms the final corpus of 37,077 curated clips.

![Figure 1: Harvested Xeno-Canto Audio Corpus Breakdown](../figures/fig01_corpus_breakdown.svg)

To then link acoustic similarity with traits and phylogeny, I used CladeTree (McTavish et al., 2025; https://doi.org/10.1073/pnas.2409658122), BirdTree (Jetz et al., 2012; https://doi.org/10.1038/nature11631), and AVONET (Tobias et al., 2022; https://doi.org/10.1111/ele.13898).

Across vocal-learning lineages, the dataset spans 4,203 Oscines (47.70%; median 5 clips, 95.61% solo), 2,756 Other Non-Learners (31.28%; median 4 clips, 94.97% solo), 1,270 Suboscines (14.41%; median 5 clips, 96.73% solo), 295 Hummingbirds (3.35%; median 4 clips, 93.96% solo), and 288 Parrots (3.27%; median 4 clips, 92.78% solo).

Throughout the writeup, I have tagged every finding into three buckets:
1. Literature-Aligned - matches established bioacoustic or evolutionary theory
2. Novel / Contrary - survives clade-size, sample-size, geographic, and model controls
3. Methodological / Data Artifact - driven by clip scarcity, 2D UMAP distortion, window signal-to-noise ratio, or Perch 2.0 pretraining

## 2. Embeddings

I converted each species' recordings (up to three songs and three calls, embedded separately using 5-second vocalization windows) into 1,536-dimensional embeddings using Perch 2.0 (van Merriënboer et al., 2025; https://doi.org/10.48550/arXiv.2508.04665). Following Ghani et al. (2023; https://doi.org/10.1038/s41598-023-49989-z), I represented each species by the centroid of its recordings. Prior to estimating the centroid, I removed intra-species outliers using a pairwise cosine similarity threshold (for 3 clips: closest-pair cosine ≥ 0.60 with a ≥ 0.15 gap to the third clip; for >3 clips: remaining mean cosine ≥ 0.55 with a ≥ 0.18 gap, alongside Perch logit-mismatch outliers ≥ 3.0–3.5).

The final embedding dataset contained 7,732 species with both calls and songs, 317 with only songs, and 757 with only calls (plus 6 untagged fallback species, totaling 8,812 species).

## 3. UMAP Distortion & Perch 2.0 Audit

I audited the 2D UMAP visualization against the full 1,536-D embedding space by looking at the principal components. Interestingly, the top 50 principal components captured only 37.3% of total embedding variance in Songs and 37.5% in Calls, showing the high dimensionality of avian vocalizations.

To evaluate the UMAP 2D projection, I used neighborhood preservation metrics (Venna & Kaski, 2001; https://doi.org/10.1007/3-540-44668-0_68) to investigate if nearby points in 2D were truly close in 1,536-D (Trustworthiness = 0.870 in Songs, 0.869 in Calls) and whether true neighbors in 1,536-D stayed nearby in 2D (Continuity = 0.949 in Songs, 0.939 in Calls). However, top-10 nearest-neighbor Recall@10 drops to 14.2% in Songs and 13.2% in Calls. Consequently, 2D UMAP is useful for visual navigation, but all nearest-neighbor and evolutionary tests in this report are computed directly in the full 1,536-D space.

Subsequently, I wanted to verify whether the taxonomic clustering or lack thereof in certain species was due to lack of data, real similarities, or pretraining data (van Merriënboer et al., 2025; https://doi.org/10.48550/arXiv.2508.04665). I stratified species by Perch's own target-species confidence score (`target_logit`) and found that the percentage of species whose closest acoustic neighbor was in the same genus rises from 28.8% in the lowest decile (mean logit = 2.22, n = 657) to 39.5% in the highest decile (mean logit = 13.37, n = 656) in Songs, and from 19.3% (mean logit = 1.30, n = 694) to 43.3% (mean logit = 12.74, n = 693) in Calls, while same-family precision climbs from 45.2% to 55.0% in Songs and from 32.4% to 56.7% in Calls.

I then ran a multivariable logistic regression controlling for clip count, genus size, genus completeness, and solo-recording fraction; `target_logit` remained a strong independent predictor of both same-genus matching (Songs: OR = 1.17 per SD, z = 5.44, p = 5.2e-8; Calls: OR = 1.39 per SD, z = 11.53, p = 9.2e-31) and same-family matching (Songs: OR = 1.13 per SD, z = 4.65, p = 3.3e-6; Calls: OR = 1.29 per SD, z = 9.82, p = 9.5e-23).

This could indicate three things:
1. The data I scraped was not enough.
2. The pretraining data did not contain enough data for rare and sister species.
3. The closest acoustic relatives were genuinely not the closest evolutionary species (Seddon, 2005; https://doi.org/10.1111/j.0014-3820.2005.tb00906.x).

![Figure 2: Perch 2.0 Confound Audit](../figures/fig02_perch_confound_audit_sc.svg)

## 4. Why Most Sister Species Don't Match: Missing Data vs. Real Divergence

Across the full 1,536-D embedding space, the closest acoustic neighbor fell outside the species' own genus for 65.6% of species in Songs (34.4% same-genus, 50.9% same-family; n = 7,449) and 71.5% of species in Calls (28.6% same-genus, 46.0% same-family; n = 7,835).

I then removed the species that were the only representative of their genus (834 species in Songs and 849 species in Calls). Excluding these samples hardly changed the result to 61.3% in Songs (38.7% same-genus; n = 6,615) and 68.0% in Calls (32.0% same-genus; n = 6,986).

Within multi-species genera, adding recordings substantially improved same-genus matching: from 1 to 2 to 3 clips, same-genus precision rose from 26.4% (n = 644) to 36.3% (n = 2,426) to 42.6% (n = 3,545) in Songs, and from 21.7% (n = 674) to 30.5% (n = 2,709) to 35.1% (n = 3,603) in Calls. Interestingly, even when restricting to 100%-complete genera where species had 3 solo clips, the non-genus gap stayed at 65.7% in Songs (34.3% same-genus; n = 865) and 74.5% in Calls (25.5% same-genus; n = 886).

I also ran a multivariable logistic regression (binomial GLM) to test which sampling and taxonomic factors predicted same-genus matching, formulated as `nn1_same_genus ~ z_clips + z_logit + log_genus_size + complete_gen + z_solo`.

Genus size (`log(genus_size)`) was the strongest raw predictor of same-genus matching in both Songs (OR = 1.89, z = 19.18, p = 5.4e-82) and Calls (OR = 1.63, z = 14.39, p = 6.0e-47), which explained why smaller 100%-complete genera (median 4 species vs. 8 across all multi-species genera) showed lower raw precision. Together, these controls showed that while recording scarcity and genus size inflated the gap, a majority of sister species genuinely diverged acoustically from one another, consistent with reproductive character displacement (Seddon, 2005; https://doi.org/10.1111/j.0014-3820.2005.tb00906.x). For example, even though all 6 species of *Cercomacroides* antbirds were sampled in Songs with 3 solo clips, the Dusky Antbird's closest acoustic neighbor was the Black-tailed Antbird (*Myrmoborus*, cosine = 0.699) rather than any of its 5 congeners.

![Figure 3: Clip Count, Genus Completeness, and Same-Genus Matching](../figures/fig02_clip_count_vs_accuracy_sc.svg)

## 5. Global Phylogenetic Signals of Bird Song

To test whether acoustic similarity tracked avian evolutionary history beyond nearest-neighbor genus matches, I quantified global phylogenetic signal separately in Songs and Calls across three trees: CladeTree (McTavish et al., 2025; https://doi.org/10.1073/pnas.2409658122), a DNA-sequenced-only subset of CladeTree removing taxonomically grafted tips, and BirdTree (Jetz et al., 2012; https://doi.org/10.1038/nature11631).

To avoid inflated errors from Mantel tests (Harmon & Glor, 2010; https://doi.org/10.1111/j.1558-5646.2010.00973.x), I paired 1,536-D Partial Mantel tests (controlling for great-circle geographic distance) with two tree-based models: Pagel's lambda on PC1-PC5 across every species in each layer, and Adams' multivariate K_mult on the top 50 PCs (Adams, 2014; https://doi.org/10.1093/sysbio/syu030).

Across all three trees and all three metrics, both Songs and Calls showed highly significant global phylogenetic signal, with Songs consistently out-tracking Calls. On CladeTree, Songs achieved a Partial Mantel r = 0.2285 (p = 0.001, n = 1,200), Pagel's lambda = 0.869-0.927 across PC1-PC5 (median 0.901, n = 7,449), and K_mult = 0.1551 (p = 0.003), while Calls showed Partial Mantel r = 0.1666 (p = 0.001, n = 1,201), Pagel's lambda = 0.839-0.917 (median 0.889, n = 7,835), and K_mult = 0.1486 (p = 0.003).

Restricting to DNA-sequenced-only tips yielded nearly identical results (Songs: r = 0.1998, median lambda = 0.899, K_mult = 0.1764; Calls: r = 0.1656, median lambda = 0.887, K_mult = 0.1748; all p <= 0.003), and BirdTree confirmed the pattern (Songs: r = 0.2518, median lambda = 0.841; Calls: r = 0.2125, median lambda = 0.828; all p = 0.001). Together, high lambda (~0.89-0.90) paired with low but significant K_mult (~0.15-0.18) indicated that macro-scale vocal structure strongly followed avian ancestry, while individual lineages evolved faster and diverged more than expected under pure Brownian motion, consistent with prior cross-clade evidence of deep phylogenetic signal in avian vocalizations (Arato & Fitch, 2021; https://doi.org/10.1098/rstb.2020.0241).

## 6. Do Vocal Learners and Non-Learners Show Differential Phylogenetic Clustering?

Similar to Arato & Fitch (2021; https://doi.org/10.1098/rstb.2020.0241), I investigated if evolutionary clustering differed between vocal learners and non-vocal learners using a GLM. Vocal learners included Oscines (n = 3,696 Songs, 3,718 Calls), Parrots (n = 203 Songs, 270 Calls), and Hummingbirds (n = 228 Songs, 258 Calls). Non-vocal learners included Suboscines (n = 1,191 Songs, 1,171 Calls; used as the baseline reference group) and Other Non-Learners (n = 2,131 Songs, 2,418 Calls) (Beecher & Brenowitz, 2005; https://doi.org/10.1016/j.tree.2005.01.004; Mason et al., 2017; https://doi.org/10.1111/evo.13159).

I ran 2 different GLMs. Firstly, I divided the data into 2 groups (vocal learners vs. non-vocal learners) and 5 groups. The GLM was formulated as `nn1_same_family ~ is_vocal_learner + log_fam_size + z_clips + z_logit + z_solo` (and equivalently for `nn1_same_genus` with `log_gen_size`, plus 5-group models contrasting each clade against Suboscines).

The two-group model found no family-level difference over non-learners after controlling for clade size, clip count, Perch confidence, and solo fraction (Songs Family OR = 1.07, p = 0.14; Calls Family OR = 0.93, p = 0.14), and only a modest negative effect at the genus level (Songs OR = 0.89, p = 0.033; Calls OR = 0.83, p = 5.0e-4). When matching raw probabilities, Suboscines appeared more conserved than Oscines (Songs: 54.2% vs. 49.2%; Calls: 50.0% vs. 41.6%). However, this was due to the larger median family size of Suboscines (284 in Songs, 279 in Calls) compared to Oscines (84 in Songs, 82 in Calls).

Once controlled for family size, Oscines matched or slightly exceeded Suboscines (Songs Family OR = 1.15, p = 0.057; Calls OR = 0.99, p = 0.93; Genus OR = 0.97 in Songs and 1.00 in Calls).

In the 5-group GLM, Parrots showed the strongest evolutionary cohesion of any avian group, with over twice the odds of matching their own family and genus in both Songs (Family OR = 2.01, p = 2.0e-5; Genus OR = 2.47, p = 5.8e-7; 531x chance) and Calls (Family OR = 2.45, p = 1.2e-9; Genus OR = 2.97, p = 2.2e-12; 473x chance), alongside the highest within-clade Partial Mantel correlations (Songs r = 0.306, Calls r = 0.296, both p = 0.001) compared to Suboscines. Hummingbirds were the opposite with very high family clustering (Songs 71.5%, OR = 2.32, p = 2.3e-7; Calls 62.4%, OR = 1.70, p = 2.5e-4) but weak genus clustering (Songs 17.5%, OR = 0.54, p = 0.0025; Calls 18.0%, OR = 0.83, p = 0.34) and the lowest Pagel's lambda of any clade (median 0.480 in Songs, 0.390 in Calls). Meanwhile, Oscine songbirds did not lose macro-phylogenetic structure relative to innate Suboscines, showing higher multivariate K_mult (Songs 0.330 vs. 0.245; Calls 0.292 vs. 0.212) and comparable or higher Partial Mantel correlations (Songs 0.152 vs. 0.145; Calls 0.136 vs. 0.103; all p <= 0.003), consistent with Arato & Fitch (2021; https://doi.org/10.1098/rstb.2020.0241).

![Figure 4: Null-Corrected Taxonomic Matching and Controlled Odds Ratios Across Vocal-Learning Clades](../figures/fig03_vocal_learning_sc.svg)

## 7. Songs vs. Calls: Do Songs Track Phylogeny Better Than Calls?

To directly compare songs and calls within the exact same species without species-composition bias, I paired the 7,178 species that had both Song and Call embeddings and applied paired McNemar tests. Contrary to Friis et al. (2021; https://doi.org/10.1038/s41598-021-90775-6), I found that Songs outperformed Calls across every global metric. Same-family matching was 50.53% in Songs vs. 45.82% in Calls (+4.71 percentage points, McNemar p = 1.6e-11), and same-genus matching was 37.46% vs. 31.07% (+6.40 percentage points, p = 6.2e-21). This advantage was not driven by clip-count imbalance since restricting to species with exactly 3 Song clips and 3 Call clips (n = 2,045) widened the gap to +5.04 percentage points for families (56.14% vs. 51.10%, p = 1.0e-4) and +7.72 percentage points for genera (41.96% vs. 34.24%, p = 2.4e-9).

Tree-based models on the same paired species confirmed stronger phylogenetic signal in Songs than Calls. Songs had higher Pagel's lambda on all 10 of the top 10 PCs (0.838-0.927 vs. 0.765-0.915), higher Partial Mantel correlation between 1,536-D acoustic distance and phylogenetic distance controlling for geography (r = 0.2115 vs. 0.1689, n = 1,000, both p = 0.001), and higher K_mult (0.1758 vs. 0.1649, both p = 0.005).

Across clades, the Song advantage was largest in Oscines (n = 3,553 paired; +6.90 percentage points for families, p = 2.0e-11; +8.33 percentage points for genera, p = 6.6e-17) and Suboscines (n = 1,157; +3.72 percentage points for families, p = 0.039; +7.74 percentage points for genera, p = 7.0e-6), as well as in cuckoos (Cuculiformes: +14.55 percentage points, p = 0.008) and owls (Strigiformes: +11.52 percentage points, p = 0.023). In contrast, calls showed higher phylogenetic signal in hawks and eagles (Accipitriformes, n = 101: Calls 57.43% vs. Songs 43.56%, -13.86 percentage points, p = 0.030) and Hummingbirds (Partial Mantel r = 0.2291 vs. 0.1888 and K_mult = 0.1973 vs. 0.1818).

I hypothesized two reasons for the deviation from Friis et al. (2021; https://doi.org/10.1038/s41598-021-90775-6), who used sound frequency alone. Firstly, 1,536-D embeddings capture multi-syllable timbre and body-size-constrained long-range acoustics (Friis et al., 2021) whereas short alarm calls often converge across unrelated families (Fallow et al., 2013; https://doi.org/10.1098/rspb.2012.2539). Secondly, continuous songs fill Perch 2.0's fixed 5-second window with higher signal-to-noise ratio than brief calls (van Merriënboer et al., 2025; https://doi.org/10.48550/arXiv.2508.04665), alongside community-labeled Xeno-Canto song-vs-call tags in non-passerines.

![Figure 5: Paired Songs vs. Calls Taxonomic Precision and Phylogenetic Signal](../figures/fig04_songs_vs_calls_phylo.svg)

![Figure 6: Order-Level Songs vs. Calls Asymmetry](../figures/fig04_songs_vs_calls_by_order.svg)

## 8. Body Size, Beaks & Forests: Decoding Perch's Top Two Axes with AVONET

To test which morphological and ecological traits structured Perch 2.0's acoustic space independently of shared ancestry, I joined the Song (n = 7,228) and Call (n = 7,603) embeddings with AVONET traits (Tobias et al., 2022; https://doi.org/10.1111/ele.13898). Since several morphological traits were highly correlated (r = 0.78-0.81 with log10 body mass), I ran a PCA on log10 body mass, beak length, beak width, and beak depth to create three orthogonal principal components. The first PC (`z_morph_pc1`) represented overall body and beak size (83.2% variance in Songs and 84.1% in Calls), the second PC (`z_morph_pc2`) represented beak slenderness (9.8% and 9.4%), while the third (`z_morph_pc3`) represented relative beak size for mass (5.1% and 4.8%).

Subsequently, I ran separate phylogenetic regressions (PGLS with Pagel's lambda on CladeTree) using each acoustic PC (PC1-PC5) from Perch's embeddings as the response variable. The PGLS model was formulated as `PCk ~ z_morph_pc1 + z_morph_pc2 + z_morph_pc3 + z_hab_open + z_migration + lifestyle`.

For Songs, PGLS R2 was 12.1% (lambda = 0.884) on PC1 and 18.9% (lambda = 0.830) on PC2, while PC3-PC5 retained only 1.4-4.0%. For Calls, PGLS R2 was 10.6% (lambda = 0.856) on PC1 and 19.4% (lambda = 0.816) on PC2, while PC3-PC5 retained 1.5-3.9%.

Acoustic PC1 was influenced the most by `z_morph_pc1` (Songs t = -22.32, p = 8.7e-107, PGLS R2 = 6.7%; Calls t = -25.14, p = 5.3e-134, PGLS R2 = 8.3%), which is consistent with how vocal tract allometry determines vocal traits (Ryan & Brenowitz, 1985; https://doi.org/10.1086/284398; Mikula et al., 2021; https://doi.org/10.1111/ele.13662). `z_morph_pc2` and `z_morph_pc3` had weak or non-significant global effects on PC1 (Songs p = 0.015 and 0.38; Calls p = 0.22 and 0.99; Podos, 2001; https://doi.org/10.1038/35051570).

Acoustic PC2 was dominated by habitat openness (`z_hab_open`: Songs t = +29.46, p = 3.2e-180, PGLS R2 = 12.3%; Calls t = -32.38, p = 1.4e-215, PGLS R2 = 14.0%). Full 1,536-D Partial Mantel tests controlling for CladeTree phylogeny (n = 1,166) confirmed the same two drivers, with `z_morph_pc1` (Songs r = 0.163, Calls r = 0.196, both p = 0.002) and `z_hab_open` (Songs r = 0.206, Calls r = 0.192, both p = 0.002) playing a large role, while beak shape (`z_morph_pc2` and `z_morph_pc3`) was minimal (r = 0.015 and 0.017). While these results agreed with the AAH (Morton, 1975; https://doi.org/10.1086/282971; Cardoso & Price, 2010; https://doi.org/10.1007/s10682-009-9317-1; Bacquelé et al., 2026; https://doi.org/10.1126/science.aee6239), they contrasted with studies finding weak or no global habitat effect (Boncoraglio & Saino, 2007; https://doi.org/10.1111/j.1365-2435.2006.01207.x; Mikula et al., 2021; https://doi.org/10.1111/ele.13662; Friis et al., 2021; https://doi.org/10.1038/s41598-021-90775-6; Sebastianelli et al., 2022; https://doi.org/10.1111/ele.14102). I hypothesized that this disagreement was due to three reasons: (a) confounding variables - habitat alone explained only 12.3-14.0% of PC2, with lifestyle and migration accounting for 6.5% (residual phylogeny lambda = 0.82-0.83); (b) the literature itself is divided on the veracity of the AAH (Cardoso & Price, 2010; Mikula et al., 2021; Friis et al., 2021; Sebastianelli et al., 2022; Bacquelé et al., 2026), which could be due to each study measuring different acoustic properties: Mikula et al. (2021) measured global peak song frequency, Cardoso & Price (2010) measured community-level song frequency across open vs. closed Mediterranean habitats, and I measured 1,536-D deep acoustic embeddings capturing timbre, frequency, and temporal modulation; and (c) since the recordings were from the field, there was a chance that Perch 2.0 picked up habitat-specific soundscapes from the background.

![Figure 7: AVONET Trait Variance Explained and Independent PGLS t-Statistics](../figures/fig05_ols_vs_pgls_r2_sc.svg)
