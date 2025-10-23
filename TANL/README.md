

# Discourse Parsing (TANL)

This project provides a framework for training and evaluating a T5-based sequence-to-sequence model for discourse structure parsing. It identifies argumentative components and their relations within a text, based on the TANL (Text-As-Node-List) format.


##  Project Structure

Your project directory should be set up as follows. The `discourse_graph` module and the `444_ARC_full_extension` data directory are essential for the script to run.

```
.
├── 444_ARC_full_extension/  # Data directory
│   ├── train.json
│   ├── dev.json
│   └── test.json
├── discourse_graph/         # Project-specific module
│   └── ...
├── models/                  # Pre-trained model files
│   └── ...
├── config_arc.ini           # Main configuration file
├── requirements.txt         # Python dependencies
├── run_vanilla.py           # Main script for training and testing
└── val.py                   # Script to validate dataset spans
```

-----



##  Dataset

The model expects the data to be in JSON format, split into `train.json`, `dev.json`, and `test.json` files, located in a directory specified in the `run_vanilla.py` script (e.g., `444_ARC_full_extension/`).

### Validating the Dataset

A validation script, `val.py`, is provided to check if the character start/end indices in your JSON files correctly match the extracted text spans. This is crucial for data integrity.

To run the validation on a specific data file:

```bash
python val.py path/to/your/datafile.json
```

Example:

```bash
python val.py 444_ARC_full_extension/train.json
```

-----

## ⚙️ Configuration

All training, evaluation, and model parameters are defined in the **`config_arc.ini`** file.



##  How to Run

The main script for executing the training and testing pipeline is `run_vanilla.py`.

### 1\. Training and Evaluation

To start a run using the settings from `config_arc.ini`, simply execute the script:

```bash
python run_vanilla.py
```

The script will:

1.  Load the dataset and the model.
2.  Start the training loop for the number of steps defined in `num_steps`.
3.  Every `step_interval`, it will evaluate the model on the development set (`dev.json`).
4.  If the model's combined F1 score on the dev set improves, it saves a new "best checkpoint".
5.  After each evaluation, it also runs on the test set and saves the predictions.
6.  Once training is complete, it performs a final evaluation on the test set using the best saved checkpoint.



##  Output

All results, logs, and model checkpoints are saved in the `./results/` directory. The exact path is dynamically generated based on the configuration: `./results/{dataset_name}-{variant_name}-{model_name_or_path}-steps{num_steps}-BS{batch_size}-seq{max_seq_length}`.

Inside this output directory, you will find:

  * **`log.txt`**: A detailed log file containing training progress, evaluation scores for both dev and test sets at each checkpoint, and any example outputs printed to the console.
  * **`pred.txt`**: A text file containing the model's raw predictions on the test set. The predictions are appended to this file after each evaluation step during training.
  * **`best_checkpoint/`**: This directory contains the best performing model checkpoint (model weights, tokenizer config, etc.) based on the combined F1 score on the development set.
      * Inside this folder, you will also find JSON files (e.g., `val_results_2200.json`, `test_results_2200.json`) that store the detailed metrics from the evaluation step where this checkpoint was saved.
  * **`best_checkpoint_test_score.json`**: A JSON file with the final performance metrics of the best model on the test set.