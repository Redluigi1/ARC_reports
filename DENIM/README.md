
# End-to-End Argumentation Mining with Discourse Structure (DENIM)

This repository provides a full pipeline for the ACL 2024 paper, "[Discourse Structure-Aware Prefix for Generation-Based End-to-End Argumentation Mining](https://github.com/seq-to-mind/DSG-Prefix)". It includes a three-part data preprocessing pipeline to enrich the ARC dataset with discourse structure information and a script to train and evaluate the end-to-end model.

##  Prerequisites

### Environment

To set up the environment, install the required packages. A partial list is provided below, with the full list available in `requirements.txt`.

```
ipdb==0.13.9
nltk==3.8.1
numpy==1.21.5
pandas==1.3.5
scikit_learn==1.0.2
tensorboardX==2.5.1
torch==1.9.1
tqdm==4.66.1
transformers==4.18.0
```

### Models & Parsers

You must download and place the following models and parsers in the correct directories before running the scripts:

1.  **BART Model**: Download the `bart-base` model from Hugging Face and place it in the `./pretrained_model/` directory.
2.  **DMRST Parser**:
      * Clone the [DMRST\_Parser repository](https://github.com/seq-to-mind/DMRST_Parser).
      * Place the cloned folder, named `DMRST_Parser-main`, in the project's root directory.
      * Download the parser's pretrained checkpoint (`multi_all_checkpoint.torchsave`) and place it inside `DMRST_Parser-main/depth_mode/Savings/`.
      * The parser also requires the `xlm-roberta-base` model(at `DMRST_Parser-main/pretrained_model`), which `prepare_data_part2_rst_logits.py` will attempt to download automatically if it's not found locally.

-----

##  Project Directory Structure

Ensure your project follows this structure for the scripts to work correctly.

```
.
├── config/
│   └── AAEC.json               # <-- Model & training configuration
├── data_preparation/
│   ├── prepare_data_part1.py
│   ├── prepare_data_part2_rst_logits.py
│   ├── prepare_data_part3.py
│   │
│   ├── 444_ARC_full_extension/   # <-- INPUT: Raw ARC dataset
│   │   ├── train.json
│   │   ├── dev.json
│   │   └── test.json
│   │
│   ├── ARC_part1/                # <-- OUTPUT of Part 1 / INPUT for Part 3
│   ├── ARC_part2_RST_logits/     # <-- OUTPUT of Part 2 / INPUT for Part 3
│   └── final_formatted_data/     # <-- FINAL OUTPUT of data pipeline
│       ├── train.json
│       ├── dev.json
│       └── test.json
│
├── models/
│   ├── train_and_eval.py         # <-- Main training script
│   ├── model.py
│   ├── data.py
│   └── ... (other model files)
│
├── output/                     # <-- Training outputs (logs, models, predictions)
│
├── pretrained_model/
│   └── bart-base/              # <-- BART model files
│
└── DMRST_Parser-main/
    └── ... (DMRST Parser files and models)
```

-----

## ⚙️ Data Preparation Pipeline

This is a three-step process. **You must run these scripts sequentially.**



### Step 1: Process Argumentative Components

This script tokenizes the raw text, extracts Argumentative Components (ACs) and Relations (ARs), handles truncation, and saves the intermediate data.

  * **Script:** `prepare_data_part1.py`
  * **Input:** Raw JSON files in `data_preparation/444_ARC_full_extension/`.
  * **Output:** Processed files in `data_preparation/ARC_part1/`.

### Step 2: Generate Discourse (RST) Logits

This script uses the DMRST Parser to perform discourse analysis and generate Rhetorical Structure Theory (RST) logits.

  * **Script:** `prepare_data_part2_rst_logits.py`
  * **Input:** Raw JSON files in `data_preparation/444_ARC_full_extension/`.
  * **Output:** Files with RST logits in `data_preparation/ARC_part2_RST_logits/`.

### Step 3: Combine and Finalize Data

This final script merges the outputs from the first two steps to create the final dataset ready for model training.

  * **Script:** `prepare_data_part3.py`
  * **Input:** Files from `data_preparation/ARC_part1/` and `data_preparation/ARC_part2_RST_logits/`.
  * **Output:** The final dataset in `data_preparation/final_formatted_data/`.

### How to Run

After correcting the paths inside the scripts, execute them from the **project root directory**:

```bash
# Step 1: Process argument components
python data_preparation/prepare_data_part1.py

# Step 2: Generate RST logits
python data_preparation/prepare_data_part2_rst_logits.py

# Step 3: Combine and create the final dataset
python data_preparation/prepare_data_part3.py
```

After completion, the prepared data will be in the `data_preparation/final_formatted_data/` directory.

-----

##  Model Training & Evaluation

Once the data is prepared, you can train and evaluate the model.

### 1\. Update Data Paths in `train_and_eval.py`

The training script needs to know where to find the processed data. Open `models/train_and_eval.py` and modify the following lines to point to your final formatted data:

```python
#
# ... inside models/train_and_eval.py
#
with open('/path_to_train.json', 'r', encoding='utf-8') as fp:
    data_train = json.load(fp)

with open('/path_to_test.json', 'r', encoding='utf-8') as fp:
    data_test = json.load(fp)

with open('/path_to_dev.json', 'r', encoding='utf-8') as fp:
    data_valid = json.load(fp)
```

**Replace `/path_to_...` with the correct relative or absolute paths**, for example:
`'../data_preparation/final_formatted_data/train.json'`

### 2\. Configure Training Parameters

Hyperparameters and other settings (like GPU device, batch size, and learning rates) are defined in `config/AAEC.json`.

### 3\. Run Training

Navigate to the `models` directory and run the training script.

```bash
cd models
python train_and_eval.py -c ../config/ARC.json
```

The script will:

  * Create a timestamped output directory inside `./output/`.
  * Save the configuration, logs (`train.log`), and TensorBoard summaries in that directory.
  * Periodically evaluate the model on the development set and save the best-performing model checkpoint (`best_model.mdl`).
  * Save predictions for the dev and test sets (`pred.dev.json`, `pred.test.json`).
  * Log training progress and evaluation scores to the console and the log file.

-----

