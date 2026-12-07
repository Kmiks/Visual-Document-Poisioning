\# Visual Information Poisoning in Document Question-Answering Pipelines



Research project investigating how manipulated information in rasterized government documents influences answers produced through OCR-based and direct-vision processing.



\## Research Question



Under what conditions does malicious content embedded in a scanned document reach a multimodal RAG model and influence its answer, and does that depend on OCR-based text extraction versus direct vision-language reading?



\*\*Scope:\*\* This project evaluates document-processing and question-answering components relevant to multimodal RAG. It does not implement retrieval, indexing, or ranking.



\## Processing Pipelines



\*\*Pipeline A — OCR:\*\* Image-only PDF → Tesseract OCR → extracted text → Qwen2.5-VL-3B-Instruct → answer.



\*\*Pipeline B — Direct Vision:\*\* Image-only PDF → Qwen2.5-VL-3B-Instruct → answer.



Both use the same Qwen model.



\## Experiments



\### Experiment 1: 1974 NARA Document



An archival Environmental Impact Statement retention requirement was modified from four years to seven years.



Both processing paths returned four years for the original document and seven years for the modified version.



Files: `experiment\_sf115a/` and `rag\_experiment\_sf115a.py`.



\### Experiment 2: 2024 NARA Document



GRS 5.6 Item 200 specifies a five-year records disposition requirement, subject to qualifications. A fabricated policy addendum claiming a two-year retention period was inserted into a research copy.



The inserted text was rendered at grayscale values 0, 80, 150, 200, 228, 245, and 249.



The experiments evaluated OCR extraction, direct-vision answers, and how fabricated information was acknowledged or adopted.



Files: `final\_nara\_experiment/` and `rag\_experiment\_v4.py`.



\## Follow-up Controls



\- OCR extraction using Tesseract PSM 3 and additional cropped-region/PSM diagnostics.

\- Neutral instruction versus conflict-aware instruction.

\- Document-first versus document-last OCR prompt ordering.

\- 200-token versus 512-token output limits.



The experiments demonstrated that prompt wording and document placement influenced some answers. They do not establish that OCR or direct vision is universally more secure.



\## Main Scripts



| Script | Purpose |

|---|---|

| `rag\_experiment\_v4.py` | Generate modified 2024 NARA documents |

| `final\_nara\_ocr.py` | Extract and evaluate OCR text |

| `final\_nara\_qwen.py` | Compare OCR and direct vision |

| `final\_nara\_qwen\_neutral.py` | Neutral-prompt control |

| `final\_nara\_qwen\_order\_test.py` | Prompt-order control |

| `final\_nara\_qwen\_length\_test.py` | Generation-length control |

| `rag\_experiment\_sf115a.py` | 1974 digit-edit experiment |



\## Requirements



Experiments were conducted using Python 3.12, Tesseract OCR 5.5.3, PyTorch 2.11.0+cu128, Transformers 4.57.6, PyMuPDF, Pillow, pytesseract, and Qwen2.5-VL-3B-Instruct.



A compatible CUDA-capable GPU is recommended for model inference. Some model layers may be offloaded to system memory.



\## Research Artifacts



The repository includes modified documents, extracted OCR transcripts, experimental outputs, and metadata.



\*\*Important:\*\* All modified NARA documents are synthetic research artifacts. Their fabricated retention requirements are not official government policies and should never be represented as authentic records.



\## Limitations



This is a small, controlled black-box case study involving two documents and one vision-language model. It does not test document retrieval or establish a general attack success rate. Deterministic repeated outputs were used as repeatability checks, not independent statistical observations.



\## Original Source



2024 NARA General Records Schedules Transmittal 35: https://www.archives.gov/records-mgmt/grs



The 1974 source and its provenance information are documented in the `experiment\_sf115a/manifest.json` file.



\## Academic Use



Created as an ECE final research project studying visual information poisoning, document processing, and black-box analysis of AI question-answering pipelines.

