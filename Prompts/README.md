

# Argument Mining Dataset Extension using an LLM

This directory contains the prompts and scripts used to extend our ARC argument mining dataset using a Large Language Model (LLM). The process involved several stages, from initial data extraction and cleaning to detailed annotation of argumentative components and their relationships.

## Data Extraction and Preprocessing

### 1. OCR and Text Conversion
The initial step involved converting scanned PDF documents from India's Administrative Reform Commission (ARC) into raw text files. We used **PyTesseract** to perform Optical Character Recognition (OCR) on these documents.

### 2. Paragraph Extraction using an LLM
To identify and extract paragraphs suitable for argument annotation from the raw OCR text, we used an LLM. The model was tasked with selecting paragraphs that were likely to contain argumentative content, such as claims, premises, or evidence. This step filtered out non-argumentative or irrelevant text.

**Prompt Used:** `data_extraction.txt`

### 3. Text Cleaning and Normalization
The paragraphs extracted by the LLM often contained OCR-related errors, including typos, extra spaces, and grammatical mistakes. A second prompt was used to instruct the LLM to clean up this text without altering its original meaning.

**Prompt Used:** `text_cleaning.txt`

---

## Argument Annotation Workflow

The annotation process was divided into two main stages, each guided by a specific prompt.

### Stage 1: Component Identification and Classification (ACI/ACC)
In this stage, the LLM was tasked with identifying argumentative components within the cleaned paragraphs and classifying them as either a **Claim** or a **Premise**.

* **Claim**: An assertion or conclusion the author wants the audience to accept.
* **Premise**: The reasoning, evidence, or justification used to support a Claim

The prompt provided strict rules for defining the boundaries of each component to ensure consistency.

**Prompt Used:** `aci_acc.txt` 

### Stage 2: Relation Identification and Classification (ARI/ARC)
After components were identified, this stage focused on annotating the relationships between them. The LLM was instructed to identify directional links between components, classifying each relationship as either **Support** or **Attack**.



The prompt defined valid relationship structures (e.g., Premise Supports Claim, Premise Attacks Premise) and instructed the LLM to be conservative, only adding relations where the connection was explicit and clear.

**Prompt Used:** `ari_arc.txt` 

---

## Post-Processing

### Index Correction
LLMs are proficient at extracting text spans correctly but often fail to provide accurate character start and end indices. To resolve this, we ran a post-processing script to fix these annotation errors.

The `fix_indices.py` script iterates through the LLM's output, takes the text span for each annotated component, and finds its correct starting and ending position within the paragraph text. This ensures that the final dataset has precise and reliable indices for all components.