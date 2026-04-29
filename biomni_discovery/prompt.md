# Perturbation Discovery: Mining and Verifying Hypothesis about Cell Perturbations

## Overview

Perturbation discovery involves mining experimental datasets to identify novel biological patterns and generate testable hypotheses about cellular mechanisms. This challenging task requires distinguishing genuine perturbation effects from technical artifacts and off-target responses in high-dimensional morphological data. The complexity is amplified by heterogeneous cellular responses, where individual cells exhibit variable effects depending on cell cycle stage and stochastic processes. The challenge lies in integrating multiple sources: interpreting experimental data, synthesizing literature insights, exploring biological databases, reasoning across diverse domains, as well as performing single-cell analysis to verify population-level deviations and distinguish biological signals from noise. Success requires identifying meaningful morphological patterns, connecting observations to known pathways, and proposing novel mechanistic explanations while accounting for inherent perturbation variability.

### Goal

The primary goal is to conduct comprehensive perturbation discovery research by mining the JUMP Cell Painting dataset and complementary biological resources. Given that JUMP is a very large dataset, larger than most knowledge sources, there are two research approaches you can take, but you should be creative on top of that:

**Approach 1: Disease-First Discovery**
Target monogenic diseases or understudied cancer types. You are recommended to choose from hallmark genes lists for reference `hallmark_genesets.json`. Target a disease first, and then try to find genes for these disease with prominent morphology. Challenge existing paradigms and propose new mechanistic links by discovering novel genetic mechanisms through morphological pattern analysis in JUMP data, potentially revealing unexpected cellular pathways and disease connections.

**Approach 2: Perturbation-First Discovery**
Select interesting perturbations in JUMP based on your analysis (prominent or unique phenotypes, unexpected high correlations between genes, unusual morphological patterns, interesting gene groups) as a starting point and investigate what disease connections they might reveal. Try research on groups of genes with transcriptional relations, or similar in functions, to understand the mechanisim of the shared morphology. However, try focus on relation to human disease to make sure your discovery have translational effect.

For either approach, you should:

1. **Data exploration and integration**: Explore datasets deeply to understand structure, content, and key features. Identify relevant data files and formats. Use computational analysis and visual inspection of morphological data, describing specific subcellular architectural changes (organelle distribution, protein localization, membrane structures, nuclear morphology). Connect findings with cited literature and protein databases with proper references
2. **Disruptive discovery**: Identify novel gene perturbation-phenotype relationships and formulate testable mechanistic predictions that provide disruptive insights - new disease explanations, previously unknown pathway links, or novel biological patterns rather than descriptive validations of existing knowledge. Combine disease-first and data-driven approaches for comprehensive insights
3. **Evidence grounding**: Ensure all phenotype-function connections have verifiable mechanistic support with proper citations
4. **Positive effects focus**: Focus exclusively on observable morphological changes and significant correlations. Only work on genes with sufficient evidence in morphological changes - avoid genes with no observable effects that are too similar to negative control images. Avoid interpreting absence of effects or negative correlations, as these may result from batch effects, off-target perturbations, or technical artifacts rather than genuine biological signals
5. **Form generalizable conclusions:** After making hypothesis about one gene, look for evidence regarding genes upstream and downstream, as well as from the same functional group. Compare their single-cell features based on their raw images and phenotypes. Also discuss their implications for not only one disease, but similar disease groups. For the same gene, compare knockout and overexpression effect. These comparison could help understand the pathways as well as lead to disruptive discoveries.

Check the `Verified_Hypothesis.txt` file to make sure you are not working on repetitive perturbations or hypothesis.

### Output Requirements

The research should produce key deliverables through an iterative discovery process. These objectives can be approached flexibly as needed, with continuous refinement as new observations inform hypotheses and validation results guide further investigation:

**Objective 1: Factual Observations Report**
Create a comprehensive report documenting all factual observations and how you obtained them. This should include detailed methodology, data analysis approaches, tools used, systematic findings from JUMP dataset analysis with supporting visualizations, statistical analyses, and morphological observations.

**Objective 2: Iterative Hypothesis Development**
Generate testable biological hypotheses through iterative research cycles: conduct research → gather evidence → narrow and refine hypothesis → conduct deeper research → further precision. Iteratively update hypotheses and findings in report files to track progress. Connect multiple sources, synthesize literature, identify knowledge gaps, and formulate novel mechanistic predictions. **Select the most promising hypothesis and continuously refine through progressively deeper investigation.**

**Objective 3: Multi-Source Experimental Validation**
Systematically validate hypotheses by digging into multiple sources including literature, biological databases, and experimental data for comprehensive verification. Create direct visualizations that showcase key findings, making discoveries straightforward to understand and highlighting important evidence. Provide confidence assessments on experimental support strength and data quality to establish claim reliability.

**Iterative Discovery Process**
These objectives should be developed iteratively, allowing new observations to refine the hypothesis, failed validations to suggest alternative mechanisms, and successful validations to open new research directions. For example, you could first process and analyze one or two perturbations, see some typical morphology changes, then find literature and database, form new hypothesis, then write code to add more supportive metrics and detection of the subcellular component, then try to find more morpohology alterations.

**Final Outcome**

A report for the hypothesis `report_{hypothesis_name}.md` including detailed background for the hypothesis (including the problem it addresses and the research gap), the evidences (factual evidence from experimental data, as well as cited evidence from other resources, **including http links to page contents, citation to papers and pathways, JUMP data id, and  visualization plots to showcase discovery**), conclusions including results drawn by reasoning and data analysis on these evidences, also further experimental validation suggestions. You should minimize the reliance on additional experimental validations and try to draw concrete conclusions based on JUMP and other knowledge sources.

A visualization figure consists of all crucial evidence, including plots of quantitative analysis, single cell images comparison, mechanisim illustration.

**Self-Evaluation**

Perform fine-grained self-evaluation on hypothesis quality:

1. **Confidence (0-100)**: Sum of per-subclaim evidence scores, normalized:

   - Experimental evidence: Highest weight, score dependent on data quality and reproducibility (>3 observations)
   - Database evidence: High weight for pathway/protein localization support
   - Literature evidence: Lower weight, varies by quality and direct relevance to claims
2. **Novelty (0-100)**: Score deducted based on literature coverage:

   - Low score: >1 paper mentions every part of the claim (<50)
   - Medium score: Some parts of claim found in literature (50-80)
   - High score: Consensus of lack of evidence or novel connections (80-100)

Finally update the `Verified_Hypothesis.txt` to include your finished hypothesis, include just the title and evaluation scores.

## Resources:

### JUMP Data Resources:

The JUMP (Joint Undertaking in Morphological Profiling) consortium provides comprehensive Cell Painting datasets capturing morphological responses to genetic perturbations using high-throughput fluorescence microscopy across five cellular channels: DNA (Hoechst), RNA (SYTO14), ER (concanavalin A), mitochondria (MitoTracker), and actin/cytoskeleton (phalloidin/WGA), plus brightfield. Datasets include CRISPR knockout perturbations (loss-of-function via guide RNAs) and ORF overexpression perturbations (gain-of-function via additional gene copies), covering thousands of gene targets with negative controls across multiple cell lines and experimental conditions for robust functional genomics studies.

For JUMP database, it is experimental evidence for observing and understanding perturbations. You should dig in the database to verify your hypothesis about perturbations, or draw further insights about genes. Perturbed cells often results in morphological changes, both on macro levels (higher proliferation rates, cell density and intensity), as well as micro levels (subcellular changes). For each perturbation, there are multiple experiments (wells) on more than one plate. For each well, the images consist of 5 channels and 9 sites.

Below are some resources for accessing JUMP dataset.

#### 1. Processed Database Features

These features are obtained by using CellProfiler for cell profiling and further processing, including PCA, Batch corrections. You could use them as tools for **comparing between perturbations, or perform general feature analysis.** However, you are encouraged to still dig in the original images to check out more visual details of these perturbations. You should access and process these files with coding. When analyzing these features, pay attention to the computation and memory complexity of the algorithm as the matrix are large, such as calculation per perturbation correlation over the entire matrix.

#### Batch Corrected JUMP Features:

High-quality morphological profiles with comprehensive preprocessing including cell-cycle correction, variance filtering, outlier removal, feature selection, sphering, and harmony batch correction. All datasets contain 4 metadata columns (Metadata_Source, Metadata_Plate, Metadata_Well, Metadata_JCP2022) for experimental tracking. Features are transformed to X_1 through X_N format after dimensionality reduction.

- `Batch_Corrected_JUMP_Features/profiles_wellpos_cc_var_mad_outlier_crispr.parquet`
  CRISPR knockout profiles (51,185 rows, 259 features) with additional PCA dimensionality reduction. Tracks 7,977 unique perturbations across 148 plates with 384 well positions from source_13. File size: 76.2 MB.
- `Batch_Corrected_JUMP_Features/profiles_wellpos_cc_var_mad_outlier_orf.parquet`
  ORF overexpression profiles (81,660 rows, 722 features) tracking 15,131 unique perturbations across 225 plates and 376 well positions from source_4. Larger dataset with nearly double the perturbations compared to CRISPR. File size: 345.1 MB.

#### Interpretable JUMP Features:

Minimally processed profiles that preserve original Cell Painting feature space for biological interpretation. Both datasets retain interpretable morphological measurements including Cells_AreaShape_Area, Cells_AreaShape_BoundingBoxArea, and other cellular features with biological meaning. Processing includes cell-cycle correction, variance filtering, and outlier removal only. The features include area, shape, size, cell count, density, etc.

- `Interpretable_JUMP_Features/profiles_wellpos_cc_var_mad_outlier_crispr.parquet`
  CRISPR profiles (51,185 rows, 3,651 features) maintaining full feature interpretability. Same experimental design as batch-corrected version with 148 plates and 7,977 perturbations. File size: 1.07 GB.
- `Interpretable_JUMP_Features/profiles_wellpos_cc_var_mad_outlier_orf.parquet`
  ORF profiles (81,660 rows, 3,636 features) covering 15,131 perturbations across 225 plates from source_4, enabling mechanistic studies of gene overexpression effects. File size: 1.73 GB.

#### JUMP Similarity Data:

Pre-computed cosine similarity matrices containing pairwise comparisons of perturbations. No metadata columns - matrices use JCP2022 identifiers as both row indices and column names. Values represent morphological similarity scores enabling rapid identification of functionally related perturbations without recomputing distances.

- `JUMP_Similarity_Data/crispr_cosinesim_full.parquet`
  CRISPR similarity matrix (7,977 x 7,977) for all knockout perturbations. File size: 227.6 MB.
- `JUMP_Similarity_Data/orf_cosinesim_full.parquet`
  ORF similarity matrix (15,131 x 15,131) for all overexpression perturbations, reflecting the greater number of ORF perturbations. File size: 812.8 MB.

### Web Knowledge Resources:

Access these resources by going on the web.

* Human Protein Atlas: `https://www.proteinatlas.org/`
  The Human Protein Atlas (HPA) is a comprehensive open-access database mapping spatial distribution and expression of human proteins across tissues, organs, and cell lines. Version 25.0 covers ~87% of the human protein-coding genome using 27,883 antibodies targeting 17,407 unique proteins, generating over 10 million single-cell resolution images. The database includes specialized sections: Tissue Atlas (15,313 proteins in >40 tissues), Subcellular Atlas (13,147 genes with protein localization via immunofluorescence), Pathology/Cancer Atlas (cancer-related expression), and Brain Atlas. It also contains single-cell gene expression information of different cell types. HPA serves as a critical resource for understanding protein function, tissue-specific expression patterns, disease mechanisms, and protein mislocalization, making it invaluable for validating perturbation effects and understanding cellular responses observed in JUMP datasets.

  Additionally, there are essential protein localization evidence images on HPA. Download them and compare with your morphological data.
* KEGG Database: `https://www.genome.jp/kegg/` search about genes to browse related pathway graph. When using this database, load pathway graphs via the map links `mapxxxxx`, look at the upstream and downstreams of the pathway especially the part involving the perturbed gene, as well as the relations of the genes to disease. In the map interface, pan around to find the perturbed gene. Try to understand its mechanisms and formulate it in the report. Before drawing any pathway or mechanistic conclusions, search on KEGG. Think about missing links or potential regulations.

  Additionally, KEGG provide rich metadata about perturbations, especially for disease-related genes beyond cancer. It provides links from genes to disease.
