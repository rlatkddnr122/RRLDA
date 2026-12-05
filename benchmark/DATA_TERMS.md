# Public benchmark subset

The frozen numerical features, masks, identifiers and outer splits in this directory are the subset used by RRLDA. Sequences and encoder checkpoints are excluded. The following is the upstream selection record for attribution and use conditions. Use the RNADisease-derived data for noncommercial research with attribution.

# Data terms and selection record

Reviewed for this handoff on **2026-11-03**. This document records the evidence used to select files; it is not a blanket license for the original private archive. Numerical identity and redistribution provenance are separate checks.

## Upstream handoff selection record

| Component | Basis and obligations |
|---|---|
| RNADisease-derived association masks and positive pair list | The official [download terms](https://www.rnadisease.org/download) permit noncommercial use, distribution and reproduction with citation to the original work. This handoff is for academic, noncommercial comparison. Do not interpret reported associations as independently confirmed causal relations. |
| Stable gene identifiers / HGNC mapping provenance | [HGNC CC0](https://www.genenames.org/about/license/); source acknowledgement recommended. Included node groups and splits are author-generated. |
| GENCODE v49 representative sequences | [GENCODE data access](https://www.gencodegenes.org/pages/data_access.html) and [Ensembl data disclaimer](https://asia.ensembl.org/info/about/legal/disclaimer.html) identify project-generated data as unrestricted, subject to any separately applicable third-party constraints. Preserve GENCODE v49 / GRCh38.p14 attribution and transcript identities. |
| GTEx aggregate-expression features | [GTEx Portal Data License](https://gtexportal.org/home/license) addresses redistribution with acknowledgement, no implied endorsement, and version/currentness disclosure. Only aggregate gene-expression features are supplied; no donor-level genotype or controlled-access sequence data are included. These are historical frozen data and do not represent the latest GTEx data. |
| MeSH semantic-similarity and DAG features | [NLM MeSH terms](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html). Source: U.S. National Library of Medicine, **MeSH 2026**. These are author-computed derived features, not an NLM product or endorsement. Translation files are not included. |
| Disease Ontology-derived identities / numerical text features | [DO resource terms](https://www.disease-ontology.org/resources/do-resources/) state CC0 for DO content. Six disease text-feature rows use reviewed NCBI MedGen concept labels instead of DO definitions, as recorded in the original feature report. No UMLS licensed database dump or copied definition collection is supplied. |
| Frozen RNA-FM / structure / S-BioBERT numerical features | These are the authors' computed numerical research outputs from the documented source content. Encoder code and pretrained model weights are not redistributed. This selection does not assert a license for the encoder checkpoints. See the provider references below and the retained original notices. |
| Author scientific code | `LICENSE_CODE.txt` (MIT). Original mathematical model, optimizer, splits and metric modules are unmodified. The new wrapper only narrows input loading and provides handoff commands. |
| Splits, numerical aggregates, packaging metadata | Author-generated research outputs supplied for the requested comparison; source data obligations remain applicable. |

The GTEx source snapshot is the frozen `gtex_gene_median_tpm.gct.gz`, SHA-256 `ee7201ff2f280b0de5657d4b08e9a240362d9757efed7f7bd5dba35a5f8617b8`. Its precise original acquisition date was not established from the inspected metadata. It was already frozen in the September 2026 preparation. In publications, acknowledge the GTEx Portal and identify the historical snapshot; do not invent an acquisition date or claim these data are current. The frozen feature arrays are supplied unchanged for reproducibility.

## Encoder identity and attribution

- [RNA-FM via MultiMolecule](https://huggingface.co/multimolecule/rnafm), frozen revision `7d6e73ad3b48e042b378f9a788a56ccb4d573a27`. No checkpoint or implementation is bundled.
- [S-BioBERT](https://huggingface.co/pritamdeka/S-BioBert-snli-multinli-stsb), frozen revision `21e0a553d5ef08802bacbd8331dfb93b5299c151`. The original audit did not establish an explicit redistribution license for its checkpoint. No weights are bundled; the numerical embeddings are retained for frozen-feature experiments.
- [ViennaRNA](https://www.tbi.univie.ac.at/RNA/), recorded extraction version 2.7.2. No ViennaRNA binary or library source is bundled.

Please cite RNADisease v4.0, GENCODE, HGNC, GTEx, Disease Ontology, MeSH, RNA-FM, S-BioBERT and ViennaRNA as applicable to your use, using the providers' recommended publication references. This handoff does not grant commercial rights or additional rights over upstream resources. Do not treat its MIT code license as permission to redistribute third-party weights or restricted inputs.

The RNADisease website specifies this citation: **RNADisease v4.0: an updated resource of RNA-associated diseases, providing RNA-disease analysis, enrichment and prediction.** DOI: [10.1093/nar/gkac814](https://doi.org/10.1093/nar/gkac814), PMID 36134718. The model-provider cards were also inspected on 2026-11-03; the RNA-FM conversion identifies AGPL-3.0, while the checked S-BioBERT card does not state an explicit checkpoint license. The distinction between computed numerical features and redistributed model weights is the scope of this handoff, not a finding that the checkpoints themselves have unrestricted redistribution rights.

