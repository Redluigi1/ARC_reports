import os
import sys
import torch
import numpy as np
import json

# Add DMRST_Parser-main to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'DMRST_Parser-main'))

import config
from transformers import AutoTokenizer, AutoModel
from model_depth import ParsingNet

torch.cuda.set_device(0)

relation_mapping = {
    "Attribution": [0, 34],
    "Background": [8, 14],
    "Cause": [2, 3, 6],
    "Comparison": [19, 22, 37],
    "Condition": [5, 18, 23],
    "Contrast": [15, 21, 33],
    "Elaboration": [7, 10],
    "Enablement": [1, 26],
    "Evaluation": [11, 16, 38],
    "Explanation": [12, 20, 25],
    "Joint": [36],
    "Manner-Means": [30, 35],
    "Same-Unit": [31],
    "Summary": [24, 32, 41],
    "Temporal": [4, 27, 28],
    "TextualOrganization": [13],
    "Topic-Change": [39, 40],
    "Topic-Comment": [9, 17, 29],
}

def load_arc_data(dataset_type):
    file_path = f'444_ARC_full_extension/{dataset_type}.json'
    
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    # Extract paragraph texts
    paragraphs = []
    paragraph_ids = []
    
    for item in data:
        paragraphs.append(item['paragraph'])
        paragraph_ids.append(item['id'])
    
    return paragraphs, paragraph_ids


def inference(model, tokenizer, input_sentences, batch_size):
    LoopNeeded = int(np.ceil(len(input_sentences) / batch_size))

    input_sentences = [tokenizer.tokenize(i, add_special_tokens=False) for i in input_sentences]
    all_segmentation_pred = []
    all_tree_parsing_pred = []
    all_logits = []
    
    with torch.no_grad():
        for loop in range(LoopNeeded):
            StartPosition = loop * batch_size
            EndPosition = (loop + 1) * batch_size
            if EndPosition > len(input_sentences):
                EndPosition = len(input_sentences)

            input_sen_batch = input_sentences[StartPosition:EndPosition]
            _, _, SPAN_batch, _, predict_EDU_breaks, Logits_batch = model.TestingLoss(
                input_sen_batch, input_EDU_breaks=None, LabelIndex=None,
                ParsingIndex=None, GenerateTree=True, use_pred_segmentation=True
            )
            all_segmentation_pred.extend(predict_EDU_breaks)
            all_tree_parsing_pred.extend(SPAN_batch)
            all_logits.extend(Logits_batch)
    
    return input_sentences, all_segmentation_pred, all_tree_parsing_pred, all_logits


def process_dataset(dataset_type, model, tokenizer, batch_size):
    """Process a specific dataset split and generate RST logits"""
    print(f"Processing {dataset_type} dataset...")
    
    # Load data
    try:
        paragraphs, paragraph_ids = load_arc_data(dataset_type)
        print(f"Loaded {len(paragraphs)} paragraphs from {dataset_type} dataset")
    except FileNotFoundError:
        print(f"Error: Could not find file")
        return 0
    except Exception as e:
        print(f"Error loading {dataset_type} data: {e}")
        return 0
    
    # Run inference
    try:
        input_sentences, all_segmentation_pred, all_tree_parsing_pred, Logits_batch = inference(
            model, tokenizer, paragraphs, batch_size
        )
    except Exception as e:
        print(f"Error during inference for {dataset_type}: {e}")
        return 0
    
    # Process results
    result = []
    assert len(input_sentences) == len(all_segmentation_pred) and \
           len(all_tree_parsing_pred) == len(all_segmentation_pred) and \
           len(input_sentences) == len(all_tree_parsing_pred)
    
    for i in range(len(input_sentences)):
        a_logit_batch = Logits_batch[i]
        a_relation_logit_mapping = torch.zeros([len(a_logit_batch), 18]).cuda()
        
        for j in range(len(a_logit_batch)):
            a_relation_logit = a_logit_batch[j][0]
            for k, mapping_list in enumerate(relation_mapping.values()):
                a_relation_logit_mapping[j, k] = torch.sum(a_relation_logit[[mapping_list]])
        
        result.append({
            "paragraph_id": paragraph_ids[i],
            "input_sentences": input_sentences[i],
            "all_segmentation_pred": all_segmentation_pred[i],
            "all_tree_parsing_pred": all_tree_parsing_pred[i],
            "all_relation_logits": a_relation_logit_mapping.tolist(),
        })
    
    # Create output directory if it doesn't exist
    os.makedirs('./ARC_part2_RST_logits', exist_ok=True)
    
    # Save results
    output_path = f'./ARC_part2_RST_logits/ARC_{dataset_type}_RST_logits.json'
    try:
        with open(output_path, 'w', encoding='utf-8') as file:
            json.dump(result, file, indent=4, ensure_ascii=False)
        print(f"✓ Saved RST logits for {dataset_type} dataset to {output_path}")
    except Exception as e:
        print(f"Error saving {dataset_type} results: {e}")
        return 0
    
    return len(result)


def main():
    # Configuration
    model_path = 'DMRST_Parser-main/depth_mode/Savings/multi_all_checkpoint.torchsave'  # Adjust path as needed
    batch_size = 1
    datasets_to_process = ['train', 'dev', 'test']

    print("=" * 60)
    print("ARC RST Logits Generation")
    print("=" * 60)
    print(f"Model path: {model_path}")
    print(f"Batch size: {batch_size}")
    print(f"Datasets to process: {datasets_to_process}")
    print()

    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please check the model path and try again.")
        return

    """ Load BERT tokenizer and model """
    print("Loading XLM-RoBERTa tokenizer and model...")
    try:
 
        roberta_model_path = os.path.abspath("./DMRST_Parser-main/pretrained_model/xlm-roberta-base")
        
        # Check if the local model directory exists
        if os.path.exists(roberta_model_path):
            print(f"Loading from local path: {roberta_model_path}")
            bert_tokenizer = AutoTokenizer.from_pretrained(roberta_model_path, use_fast=True)
            bert_model = AutoModel.from_pretrained(roberta_model_path)
        else:
            print("Local model not found. Downloading from Hugging Face...")
            bert_tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base", use_fast=True)
            bert_model = AutoModel.from_pretrained("xlm-roberta-base")
        
        bert_model = bert_model.cuda()
        
        # Freeze BERT parameters
        for name, param in bert_model.named_parameters():
            param.requires_grad = False
        
        print("✓ XLM-RoBERTa model loaded successfully")
    except Exception as e:
        print(f"Error loading XLM-RoBERTa model: {e}")
        return

    # Load parsing model
    print("Loading parsing model...")
    try:
        model = ParsingNet(bert_model, bert_tokenizer=bert_tokenizer)
        model = model.cuda()
        
        # Load state dict with strict=False to ignore missing/unexpected keys
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint, strict=False)
        model = model.eval()
        print("✓ Parsing model loaded successfully")
    except Exception as e:
        print(f"Error loading parsing model: {e}")
        return

    # Process each dataset
    total_processed = 0
    successful_datasets = []
    
    for dataset_type in datasets_to_process:
        print(f"\n{'-' * 40}")
        num_processed = process_dataset(dataset_type, model, bert_tokenizer, batch_size)
        
        if num_processed > 0:
            total_processed += num_processed
            successful_datasets.append(dataset_type)
            print(f"✓ Successfully processed {num_processed} paragraphs from {dataset_type}")
        else:
            print(f"✗ Failed to process {dataset_type} dataset")
    
    # Summary
    print(f"\n{'=' * 60}")
    print("PROCESSING SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total paragraphs processed: {total_processed}")
    print(f"Successful datasets: {successful_datasets}")
    print(f"Output directory: ./ARC_part2_RST_logits/")
    
    if len(successful_datasets) == len(datasets_to_process):
        print("✓ All datasets processed successfully!")
    else:
        failed = [d for d in datasets_to_process if d not in successful_datasets]
        print(f"✗ Some datasets failed: {failed}")
    
    print("Done!")


if __name__ == '__main__':
    main()