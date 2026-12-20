# Final research report verification

December 20, 2026. The requested LaTeX source, companion editable Markdown, BibTeX bibliography, and compiled PDF were created from the fixed repository aggregate reports. No raw, calibration or held-out records, prediction caches, or model checkpoints were accessed to produce the report.

## Numerical verification

- Verified 57 exact rounded Markdown table rows against aggregate JSON: all 16 held-out variants with loss/accuracy/F1/Brier/ECE, four classical baselines, six main development models, seven calibration temperatures and before/after metrics, seven held-out calibration changes and intervals, seven held-out paired loss contrasts with seed/replicate count, two token audits, direct CPU mode metrics, HTTP latency and four synthetic swap orientations. The same table data generated the LaTeX source. Confirmed all held-out variants contain 5,747 observations, total four-way partition count 57,470, seven held-out calibration loss reductions, both synthetic swap TV values zero and 71 QA tests recorded.
- Cross-checked EDA/preprocessing/splitting figures against stage summary files; source files include preprocessing, group split, feature training, balanced tokenization, transformer optimization, augmentation, symmetrization, temperature scaling, paired bootstrap and frozen evaluation, application engine and QA reports. One-epoch and two-epoch metrics and diagnostic results are retained; prior budget comparison confounded by hardware/software. The direction of the augmentation TV and position effects and reference denominators are distinguished. The report is derived from the approved aggregate results rather than a new model run.
- Verified SHA-256 of temperature artifact and calibration configuration against frozen final metrics, and 13 frozen source hashes against the temperature artifact. Existing evaluation protocol, models and calibration artifact are preserved.

## Bibliographic verification

- Chatbot Arena: Chiang et al. (2024), ICML proceedings, [PMLR](https://proceedings.mlr.press/v235/chiang24b.html).
- LLM-as-a-Judge: Zheng et al. (2023), [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
- TF-IDF term weighting: Salton and Buckley (1988), [publisher DOI](https://doi.org/10.1016/0306-4573(88)90021-0).
- Transformer and BERT: [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) and [ACL Anthology](https://aclanthology.org/N19-1423/).
- DeBERTa and DeBERTaV3: author names/title verified via [arXiv 2006.03654](https://arxiv.org/abs/2006.03654) and [arXiv 2111.09543](https://arxiv.org/abs/2111.09543); conference PDF search confirmed ICLR 2021 and 2023. Direct OpenReview pages displayed browser verification, so references link to accessible author manuscripts.
- Temperature scaling: Guo et al. (2017), [PMLR](https://proceedings.mlr.press/v70/guo17a.html).
- Bootstrap: Efron and Tibshirani (1993), [DBLP bibliographic record](https://dblp.dagstuhl.de/rec/books/sp/EfronT93.html).
- Competition dataset: [Kaggle link](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data); page yielded no readable text, so dataset-specific numbers come from the actual saved EDA and manifest reports. The bibliography includes nine academic works and the dataset reference.

## PDF and deliverables

- Compiled native LaTeX equations with portable Tectonic 0.17.0; 25 A4 pages, 18 numbered tables, 19 numbered figures (including two original diagrams; 28 reused image assets, all seven application screenshots), clickable contents and citations, page numbers. All pages raster-rendered and visually reviewed in contact sheets; tables, formulas, plots and screenshots were inspected. The final compile has no overfull boxes or undefined citations. Underfull box notices remain for long identifiers/URLs; the PDF was inspected and these do not indicate clipping. Some paired charts and screenshots are compact, with full-resolution originals under reports/figures. 
- Compile from the reports directory: `tectonic final_report.tex`. The bibliography is also provided independently as references.bib; the self-contained LaTeX bibliography avoids a separate BibTeX compilation step. No source report generator is required to edit or compile the LaTeX file.
- PDF SHA-256: ecfa11df9131f6f2cc31d46808bca75fded71c3282041cf5fb96f3c7d1ba8d29. Markdown SHA-256: 7ca82424bb6cb9747f2719e262cef3d0875ad6ac585e4bcbcc3b92d562214539. LaTeX SHA-256: c4799bd2717605f01e32b2b606fb408f0e2b15e61e9cbe8ba298d8a28a36a9e7.
- No tests, model inference, calibration or held-out evaluations were newly executed; the 71-test count is the verified application QA milestone record. The user's report request confirms manual verification of the repaired Swap Responses button.
