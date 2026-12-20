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

## 9. Cross-Continent Lookalikes & The DTW Audit

The results showed a large number of species with high similarity to species from different continents and different families. To investigate if these were real cases of cross-continent convergence (Cardoso & Price, 2010; https://doi.org/10.1007/s10682-009-9317-1; Bacquelé et al., 2026; https://doi.org/10.1126/science.aee6239) or recording artifacts, I matched every species to its nearest cross-family neighbor in the full 1,536-D space separately for Songs (n = 6,852 geo-matched species) and Calls (n = 7,178). Subsequently, I stratified pairs by great-circle Haversine distance into Sympatric (<1,000 km), Regional (1,000-3,000 km), and Allopatric (>3,000 km).

Nearly two-thirds of all cross-family lookalikes occurred in allopatry across separate continents or biogeographic realms (Songs: 63.4%, n = 4,345; Calls: 63.6%, n = 4,566), whereas only 12.5% occurred in sympatry (Songs: n = 854; Calls: n = 894). Sympatric pairs did show a modest cosine-similarity bump over allopatric pairs in both Songs (median 0.5015 vs. 0.4840, difference +0.0175, Wilcoxon p = 8.2e-15) and Calls (0.4905 vs. 0.4778, difference +0.0127, p = 3.7e-6). Additionally, cross-family lookalikes occurred in the same country 3.05x-3.06x more often than random geographic chance (Songs: 10.07% vs. 3.30% chance; Calls: 9.95% vs. 3.26% chance) and shared the same recordist 2.09x-2.11x more often than chance. However, restricting sympatric pairs to 100% solo recordings (`both_solo == TRUE`) did not reduce this local bump (within-sympatric solo vs. non-solo Wilcoxon p = 0.076 in Songs, p = 0.340 in Calls; same-country solo vs. chorus p = 0.081 in Songs, p = 0.054 in Calls), indicating that local cross-family similarity was not simply an artifact of documented background-chorus bleed, and instead likely combined shared habitat acoustics (Morton, 1975; https://doi.org/10.1086/282971; Cardoso & Price, 2010), site-level soundscapes, and sympatric signal convergence (Tobias et al., 2014; https://doi.org/10.1038/nature12874).

![Figure 8: Allopatric vs. Sympatric Cross-Family Acoustic Lookalikes (Songs-Only vs. Calls-Only)](../figures/fig06_allopatric_vs_sympatric_sc.svg)

By filtering strictly to allopatric (>3,000 km), cross-order, 100%-solo pairs (`both_solo == TRUE`), I ruled out local ambient soundscape interference and identified several acoustic lookalikes with no geographic overlap. Across all allopatric cross-family lookalikes, close to half had the same AVONET habitat density (51.3% in Songs, 49.2% in Calls) with relatively similar body sizes (mean absolute log10 mass difference = 0.354 in Songs and 0.372 in Calls, roughly a 2.3x mass ratio). Among the top 25 verified cross-order lookalikes in Songs, 18 shared the exact same habitat density, with 14 of them being dense-forest pairs. The highest cosine similarity was between the Andaman Coucal (Cuculiformes) and New Guinea Bronzewing (Columbiformes; cosine = 0.7481, 5,613 km apart), followed by repeated pairings between South American tinamous and Southeast Asian pittas such as the Gray-legged Tinamou and Black-crowned Pitta (cosine = 0.7239, 19,173 km apart). For Calls, the top pairs were the Common Ground Dove (Columbiformes) and Hume's Boobook (Strigiformes; cosine = 0.6995, 17,091 km apart), the Kea (Psittaciformes) and Ferruginous Hawk (Accipitriformes; cosine = 0.6652, 12,532 km apart), and open-habitat seabird/waterbird pairings such as the White-capped Albatross and Chilean Flamingo (cosine = 0.6599, 11,886 km apart). As discussed in Section 8, this showed further evidence consistent with the AAH; however, the reasons for the debate remained the same.

To analyze similarities in the raw audio of cross-family lookalikes, I ran a frame-level 64-band log-mel spectrogram Dynamic Time Warping (DTW) audit (Kogan & Margoliash, 1998; https://doi.org/10.1121/1.421364), separated into Songs-only (200 pairs; 271/271 clips) and Calls-only (200 pairs; 274/274 clips). This comprised 50 pairs each of Sister-Species (same genus), Sympatric Cross-Family, Allopatric Cross-Family, and Random Unrelated Null pairs per layer. Each 5-second clip was sliced into up to 100 active time frames across 64 mel frequency bands (500-10,000 Hz) to compute three metrics: (1) frame-agnostic timbre (`timbre_cosine_dist`), calculated by averaging all active frames into a single 64-band spectral profile (ignoring note order) and taking 1 minus the cosine similarity between pairs; (2) spectral centroid pitch difference (`centroid_diff_hz`), calculated as the absolute difference in each clip's energy-weighted mean frequency in Hz across the 64 mel bands; and (3) ordered DTW paired with a time-shuffled frame control (`syntax_gain = dtw_shuffled_dist - dtw_ordered_dist`), where positive values indicate shared chronological note order.

In Songs, both allopatric and sympatric cross-family lookalikes converged strongly in frame-agnostic timbre and pitch. Allopatric lookalikes were 3.5x closer in mean timbre than random pairs (median `timbre_cosine_dist` = 0.2780 vs. 0.9671, Wilcoxon p = 5.2e-11) and 7.2x closer in spectral centroid pitch (327.0 Hz vs. 2,361.5 Hz; sympatric timbre = 0.5140, p = 5.5e-8). Shuffling time frames barely affected their alignment, with `syntax_gain` indistinguishable from random chance (+0.00019, 54.0% positive) in both allopatric (+0.00201, 62.0% positive, p = 0.112) and sympatric (-0.00094, 48.0% positive, p = 0.871) cross-family pairs. By contrast, Sister-Species Songs retained significant temporal note-sequence syntax (+0.01152, 72.0% positive), outperforming both the random null (p = 1.2e-4) and allopatric cross-family lookalikes (p = 0.028). In Calls, cross-family lookalikes converged in timbre and pitch (allopatric 0.4723 vs. null 0.8581, p = 7.8e-7; sympatric 0.4923, p = 1.3e-7), while `syntax_gain` was flat across all groups including sister species (all p >= 0.10), consistent with brief calls lacking multi-syllable syntax. Together, this showed that cross-continent lookalikes such as tinamous and pittas or doves and owls sounded alike because they converged on full-spectrum vocal timbre and pitch. This used a richer acoustic measure than the single peak-frequency metrics of Mikula et al. (2021) or Friis et al. (2021) and indicated that Perch 2.0 preserved temporal note-sequence syntax specifically among closely related sister species (van Merriënboer et al., 2025; https://doi.org/10.48550/arXiv.2508.04665).

![Figure 9: Strictly Separated Songs-Only vs. Calls-Only Mel-Spectrogram DTW Audit - Timbre/Pitch vs. Note-Sequence Syntax](../figures/fig06_dtw_timbre_vs_syntax_sc.svg)

## 10. Master 3-Bucket Scorecard & Conclusion

To synthesize all empirical results across the separated Songs-only (n = 7,449) and Calls-only (n = 7,835) layers, the table below categorizes every major finding into the three transparency buckets defined in Section 1: Literature-Aligned, Novel / Contrary, or Methodological / Data Artifact.

| Section | Finding | Songs-Only Result | Calls-Only Result | Bucket |
|---|---|---|---|---|
| 3 | High dimensionality & 2D UMAP distortion | 50 PCs = 37.3% var; Recall@10 = 14.2% | 50 PCs = 37.5% var; Recall@10 = 13.2% | Methodological / Data Artifact |
| 3 | Perch 2.0 confidence (`target_logit`) bias | Genus P@1: 28.8% -> 39.5% (OR = 1.17, p = 5.2e-8) | Genus P@1: 19.3% -> 43.3% (OR = 1.39, p = 9.2e-31) | Methodological / Data Artifact |
| 4 | Sister-species non-genus gap persists in 100%-complete genera with 3 solo clips | 65.7% non-genus gap (n = 865) | 74.5% non-genus gap (n = 886) | Literature-Aligned |
| 5 | Deep global phylogenetic signal across CladeTree, SeqOnly, and BirdTree | Pagel's lambda = 0.901; r = 0.2285; K_mult = 0.1551 | Pagel's lambda = 0.889; r = 0.1666; K_mult = 0.1486 | Literature-Aligned |
| 6 | Vocal-learning paradox: Parrots highest cohesion; Hummingbirds family-vs-genus split; Oscines match/exceed Suboscines after clade-size control | Parrots Gen OR = 2.47; Oscines Fam OR = 1.15 (p = 0.057) | Parrots Gen OR = 2.97; Oscines Fam OR = 0.99 (p = 0.93) | Novel / Contrary |
| 7 | Songs out-track Calls in phylogeny across paired species (n = 7,178; and 3-vs-3 clip control) | +4.71 pp Family (p = 1.6e-11); +6.40 pp Genus (p = 6.2e-21) | Reversed in Accipitriformes (-13.86 pp, p = 0.030) and Hummingbirds | Novel / Contrary (with Window-SNR Artifact caveat) |
| 8 | Body/beak size (`z_morph_pc1`) drives Acoustic PC1; Habitat openness (`z_hab_open`) drives PC2 | PC1 PGLS R2 = 12.1% (size t = -22.32); PC2 R2 = 18.9% (hab t = +29.46) | PC1 PGLS R2 = 10.6% (size t = -25.14); PC2 R2 = 19.4% (hab t = -32.38) | Literature-Aligned (with Field Soundscape caveat) |
| 9 | Cross-continent lookalikes (>3,000 km) dominate (63.4-63.6%) and converge on timbre/pitch rather than note-sequence syntax | Timbre 3.5x closer (p = 5.2e-11); Allo syntax p = 0.112; Sister syntax p = 1.2e-4 | Timbre 1.8x closer (p = 7.8e-7); syntax flat across all groups (p >= 0.10) | Literature-Aligned & Methodological / Data Artifact |

Perch 2.0 embeddings revealed a two-scale architecture of avian vocal evolution. At macro-evolutionary scales, bird vocalizations aligned with phylogeny (Pagel's lambda = 0.89-0.90), body-size allometry (PC1), and habitat structure (PC2). Vocal learning reshaped evolutionary clustering, with strong cohesion amongst certain families such as parrots, rapid divergence in hummingbirds, and song-level phylogenetic tracking in oscines.

At fine evolutionary scales, a majority of sister species diverged acoustically from their congeners, while unrelated lineages across separate continents converged on similar full-spectrum vocal timbre and pitch without sharing chronological note-sequence syntax. While Perch 2.0 embeddings were a powerful tool, there remained gaps in the quality and availability of data, and the results above showed that using the embeddings required accounting for several confounding factors.

The report also had several shortcomings. Firstly, the data used was limited (1-3 clips per species, missing 21.1% of global bird species) and drawn from community-sourced public databases (Xeno-Canto) where song-versus-call tags, recording equipment, and background soundscapes varied across regions. Secondly, Perch 2.0 was pretrained as a supervised bird classifier on uneven species representation and fixed 5-second windows; although I statistically controlled for classifier confidence (`target_logit`) in regression models, residual pretraining and window signal-to-noise biases could not be completely eliminated. Thirdly, static 1,536-D embeddings compressed complex vocalizations without isolating the target bird from ambient habitat acoustics (such as forest reverberation) or capturing full individual repertoires, making raw-audio verification essential.

## 11. Tools and Packages Used

| Category | Tool / Package | Role in Analysis & Atlas | Citation |
|---|---|---|---|
| Bioacoustic Model | Perch 2.0 | 1,536-D avian audio embeddings & target-species logits | van Merriënboer et al. (2025), https://doi.org/10.48550/arXiv.2508.04665 |
| Vision Model | BioCLIP 2 | 768-D visual species embeddings for visual similarity | Gu et al. (2025), https://doi.org/10.48550/arXiv.2505.23883 |
| Text Model | BGE-small-en-v1.5 | Client-side plain-English sound search via Transformers.js | Xiao et al. (2024), https://doi.org/10.1145/3626772.3657878 |
| Audio Corpus | Xeno-Canto API v3 | CC-BY avian song and call field recordings | https://xeno-canto.org |
| Phylogeny | CladeTree & BirdTree | Global avian phylogenetic trees & sensitivity checks | McTavish et al. (2025), https://doi.org/10.1073/pnas.2409658122 ; Jetz et al. (2012), https://doi.org/10.1038/nature11631 |
| Trait Database | AVONET | Global avian morphological and ecological traits | Tobias et al. (2022), https://doi.org/10.1111/ele.13898 |
| R Phylogenetics | `phylolm` | Linear-time PGLS regressions and Pagel's lambda | Ho & Ané (2014), https://doi.org/10.1093/sysbio/syu005 |
| R Phylogenetics | `ape` | Phylogenetic tree manipulation and cophenetic distances | Paradis & Schliep (2019), https://doi.org/10.1093/bioinformatics/bty633 |
| R Phylogenetics | `geomorph` | Multivariate phylogenetic signal (`K_mult`) | Adams & Otárola-Castillo (2013), https://doi.org/10.1111/2041-210X.12035 |
| R Statistics | `vegan` | Partial Mantel tests controlling for geography/phylogeny | Oksanen et al. (2024), https://CRAN.R-project.org/package=vegan |
| R Visualization | `ggplot2`, `patchwork`, `dplyr`, `arrow` | Data wrangling and publication-grade SVG figures | Wickham (2016), https://doi.org/10.1007/978-3-319-24277-4 |
| Python Core | `NumPy`, `SciPy`, `scikit-learn`, `pandas` | Embedding math, STFT mel-spectrograms, DTW, k-NN metrics | Harris et al. (2020), https://doi.org/10.1038/s41586-020-2649-2 ; Virtanen et al. (2020), https://doi.org/10.1038/s41592-019-0686-2 |
| Dimensionality Reduction | UMAP | 2D interactive atlas projection | McInnes et al. (2018), https://doi.org/10.21105/joss.00861 |
| Audio Processing | FFmpeg | 5-second 22,050 Hz mono WAV window extraction for DTW | https://ffmpeg.org |
| Web Stack | React 19, TypeScript, Vite, deck.gl, Vercel | Interactive WebGL atlas, spectrogram player, and hosting | https://deck.gl ; https://vercel.com |
| AI Assistant | Google Gemini (via Antigravity) | Code generation, statistical scripting, literature verification, and web development assistance | https://deepmind.google/technologies/gemini |

## 12. References

- Adams, D. C. (2014). A generalized K statistic for estimating phylogenetic signal from shape and other high-dimensional multivariate data. *Systematic Biology*, 63(5), 685-697. https://doi.org/10.1093/sysbio/syu030
- Adams, D. C., & Otárola-Castillo, E. (2013). geomorph: an R package for the collection and analysis of geometric morphometric shape data. *Methods in Ecology and Evolution*, 4(4), 393-399. https://doi.org/10.1111/2041-210X.12035
- Arato, J., & Fitch, W. T. (2021). Phylogenetic signal in the vocalizations of vocal learning and vocal non-learning birds. *Philosophical Transactions of the Royal Society B*, 376(1836), 20200241. https://doi.org/10.1098/rstb.2020.0241
- Bacquelé, Q., Barnagaud, J.-Y., Violle, C., Theunissen, F., & Mathevon, N. (2026). The global biogeography of passerine songs. *Science*, 393(6809), 381-386. https://doi.org/10.1126/science.aee6239
- Beecher, M. D., & Brenowitz, E. A. (2005). Functional aspects of song learning in songbirds. *Trends in Ecology & Evolution*, 20(3), 143-149. https://doi.org/10.1016/j.tree.2005.01.004
- Boncoraglio, G., & Saino, N. (2007). Habitat structure and the evolution of bird song: a meta-analysis of the evidence for the acoustic adaptation hypothesis. *Functional Ecology*, 21(1), 134-142. https://doi.org/10.1111/j.1365-2435.2006.01207.x
- Cardoso, G. C., & Price, T. D. (2010). Community convergence in bird song. *Evolutionary Ecology*, 24(2), 447-461. https://doi.org/10.1007/s10682-009-9317-1
- Fallow, P. M., Pitcher, B. J., & Magrath, R. D. (2013). Alarming features: birds use specific acoustic properties to identify heterospecific alarm calls. *Proceedings of the Royal Society B*, 280(1754), 20122539. https://doi.org/10.1098/rspb.2012.2539
- Friis, J. I., Dabelsteen, T., & Cardoso, G. C. (2021). Contingency and determinism in the evolution of bird song sound frequency. *Scientific Reports*, 11, 11600. https://doi.org/10.1038/s41598-021-90775-6
- Ghani, B., Denton, T., Kahl, S., & Klinck, H. (2023). Global birdsong embeddings enable superior transfer learning for bioacoustic classification. *Scientific Reports*, 13, 22876. https://doi.org/10.1038/s41598-023-49989-z
- Gu, J., et al. (2025). BioCLIP 2: Emergent properties from scaling hierarchical contrastive learning. *Advances in Neural Information Processing Systems (NeurIPS)*. https://doi.org/10.48550/arXiv.2505.23883
- Harmon, L. J., & Glor, R. E. (2010). Poor statistical performance of the Mantel test in phylogenetic comparative analyses. *Evolution*, 64(7), 2173-2178. https://doi.org/10.1111/j.1558-5646.2010.00973.x
- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357-362. https://doi.org/10.1038/s41586-020-2649-2
- Ho, L. S. T., & Ané, C. (2014). A linear-time algorithm for Gaussian and non-Gaussian trait evolution models. *Systematic Biology*, 63(3), 397-408. https://doi.org/10.1093/sysbio/syu005
- Jetz, W., Thomas, G. H., Joy, J. B., Hartmann, K., & Mooers, A. O. (2012). The global diversity of birds in space and time. *Nature*, 491, 444-448. https://doi.org/10.1038/nature11631
- Kogan, J. A., & Margoliash, D. (1998). Automated recognition of bird song elements from continuous recordings using dynamic time warping and hidden Markov models: A comparative study. *Journal of the Acoustical Society of America*, 103(4), 2185-2196. https://doi.org/10.1121/1.421364
- Mason, N. A., Burns, K. J., Tobias, J. A., Claramunt, S., Seddon, N., & Derryberry, E. P. (2017). Song evolution, speciation, and vocal learning in passerine birds. *Evolution*, 71(3), 786-796. https://doi.org/10.1111/evo.13159
- McInnes, L., Healy, J., Saul, N., & Großberger, L. (2018). UMAP: Uniform Manifold Approximation and Projection. *Journal of Open Source Software*, 3(29), 861. https://doi.org/10.21105/joss.00861
- McTavish, E. J., et al. (2025). A complete and dynamic tree of birds. *Proceedings of the National Academy of Sciences*, 122(18), e2409658122. https://doi.org/10.1073/pnas.2409658122
- Mikula, P., et al. (2021). A global analysis of song frequency in passerines provides no support for the acoustic adaptation hypothesis but suggests a role for sexual selection. *Ecology Letters*, 24(3), 477-486. https://doi.org/10.1111/ele.13662
- Morton, E. S. (1975). Ecological sources of selection on avian sounds. *The American Naturalist*, 109(965), 17-34. https://doi.org/10.1086/282971
- Oksanen, J., et al. (2024). vegan: Community Ecology Package. *CRAN R Package*. https://CRAN.R-project.org/package=vegan
- Paradis, E., & Schliep, K. (2019). ape 5.0: an environment for modern phylogenetics and evolutionary analyses in R. *Bioinformatics*, 35(3), 526-528. https://doi.org/10.1093/bioinformatics/bty633
- Podos, J. (2001). Correlated evolution of morphology and vocal signal structure in Darwin's finches. *Nature*, 409, 185-188. https://doi.org/10.1038/35051570
- Ryan, M. J., & Brenowitz, E. A. (1985). The role of body size, phylogeny, and ambient noise in the evolution of bird song. *The American Naturalist*, 126(1), 87-100. https://doi.org/10.1086/284398
- Sebastianelli, M., Lukhele, S. M., Nwankwo, E. C., Hadjioannou, L., & Kirschel, A. N. G. (2022). Continent-wide patterns of song variation predicted by classical rules of biogeography. *Ecology Letters*, 25(11), 2448-2462. https://doi.org/10.1111/ele.14102
- Seddon, N. (2005). Ecological adaptation and species recognition drives vocal evolution in neotropical suboscine birds. *Evolution*, 59(1), 200-215. https://doi.org/10.1111/j.0014-3820.2005.tb00906.x
- Tobias, J. A., Cornwallis, C. K., Derryberry, E. P., Claramunt, S., Brumfield, R. T., & Seddon, N. (2014). Species coexistence and the dynamics of phenotypic evolution in adaptive radiation. *Nature*, 506, 359-363. https://doi.org/10.1038/nature12874
- Tobias, J. A., et al. (2022). AVONET: morphological, ecological and geographical data for all birds. *Ecology Letters*, 25(3), 581-597. https://doi.org/10.1111/ele.13898
- van Merriënboer, B., et al. (2025). Perch 2.0: The Bittern Lesson for Bioacoustics. *arXiv preprint*. https://doi.org/10.48550/arXiv.2508.04665
- Venna, J., & Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: An experimental study. *ICANN 2001*, LNCS 2130, 485-491. https://doi.org/10.1007/3-540-44668-0_68
- Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261-272. https://doi.org/10.1038/s41592-019-0686-2
- Wickham, H. (2016). *ggplot2: Elegant Graphics for Data Analysis*. Springer-Verlag New York. https://doi.org/10.1007/978-3-319-24277-4
- Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2024). C-Pack: Packed resources for general Chinese embeddings. *SIGIR 2024*. https://doi.org/10.1145/3626772.3657878
