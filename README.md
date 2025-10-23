

# ARC Dataset and Scripts Repository

This repository contains the ARC dataset, including both the original human-annotated version and extended versions created using Large Language Models (LLMs).

##  Directory Structure

### `ARC_dataset/`

This folder houses the core datasets. It is organized into three sub-folders, with each containing `train.json`, `dev.json`, and `test.json` files:

* `81_ARC_human_annotated`: The original, human-annotated dataset.
* `188_ARC_moderate_extension`: A moderately extended version of the dataset.
* `444_ARC_full_extension`: The complete, fully extended dataset.

### Script and Prompt Folders

* **`TANL/` & `DENIM/`**: These folders contain the scripts that were run on the datasets to generate performance metrics.
* **`Prompts/`**: This folder contains the specific prompts that were used with LLMs to extend the original dataset.