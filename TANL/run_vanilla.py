#!/usr/bin/env python
import os
import json
import shutil
import argparse
import configparser
import pickle
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import T5TokenizerFast, AutoConfig, AutoModelForSeq2SeqLM
from tqdm import tqdm

from discourse_graph.utils import prepare_data, decode_tanl
from discourse_graph.evaluate import BatchEvaluator


def log_print(message, log_file="log.txt"):
    print(message)
    with open(log_file, "a") as f:
        f.write(message + "\n")

def print_metrics_table(results, phase_name):
    print(f"\n{'='*60}")
    print(f"   {phase_name} METRICS")
    print(f"{'='*60}")
    print(f"{'Metric':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print(f"{'-'*60}")
    
    # Group metrics by type
    metric_groups = {
        'ACI': ['ACI_precision', 'ACI_recall', 'ACI_f1'],
        'ACC': ['ACC_precision', 'ACC_recall', 'ACC_f1'], 
        'ARI': ['ARI_precision', 'ARI_recall', 'ARI_f1'],
        'ARC': ['ARC_precision', 'ARC_recall', 'ARC_f1']
    }
    
    for metric_type, metrics in metric_groups.items():
        if all(m in results for m in metrics):
            precision = results[metrics[0]]
            recall = results[metrics[1]]
            f1 = results[metrics[2]]
            print(f"{metric_type:<15} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
    
    # Calculate and display combined F1
    combined_f1 = sum(results.get(f"{m}_f1", 0.0) for m in ['ACI', 'ACC', 'ARI', 'ARC'])
    print(f"{'-'*60}")
    print(f"{'COMBINED F1':<15} {'':<12} {'':<12} {combined_f1:<12.4f}")
    print(f"{'='*60}")

# ------------------------- CLI / config ------------------ #
# Read configurations from config.ini
config = configparser.ConfigParser()
config.read('config_arc.ini')

# Argument parsing setup
parser = argparse.ArgumentParser(description="Script for training and testing a model")

# Add arguments for each configuration value in config.ini
parser.add_argument('--do_train', type=bool, default=None, help="Whether to perform training")
parser.add_argument('--do_test', type=bool, default=None, help="Whether to perform testing")
parser.add_argument('--num_steps', type=int, default=None, help="Number of training steps")
parser.add_argument('--num_runs', type=int, default=None, help="Number of training runs")
parser.add_argument('--step_interval', type=int, default=None, help="Interval between checkpoint saves")
parser.add_argument('--learning_rate', type=float, default=None, help="Learning rate for optimizer")
parser.add_argument('--max_seq_length', type=int, default=None, help="Maximum sequence length")
parser.add_argument('--batch_size', type=int, default=None, help="Batch size for training")
parser.add_argument('--batch_size_inference', type=int, default=None, help="Batch size for inference")
parser.add_argument('--model_name_or_path', type=str, default=None, help="Pretrained model name or path")
parser.add_argument('--dataset_name', type=str, default=None, help="Name of the dataset to use")
parser.add_argument('--train_on_both', type=bool, default=None, help="Whether to train on both train and dev sets")
parser.add_argument('--variant_name', type=str, default=None, help="Variant name")
parser.add_argument('--resume_from_checkpoint', type=bool, default=None, help="Whether to resume from checkpoint")
parser.add_argument('--test_at_checkpoint', type=bool, default=None, help="Whether to test at each checkpoint")

args = parser.parse_args()

# Overwrite config values with command-line arguments, if provided
for key in vars(args):
    value = getattr(args, key)
    if value is not None:
        config.set('DEFAULT', key, str(value))

# Extract configuration values
do_train = config.getboolean('DEFAULT', 'do_train')
do_test = config.getboolean('DEFAULT', 'do_test')
num_steps = config.getint('DEFAULT', 'num_steps')
num_runs = config.getint('DEFAULT', 'num_runs')
step_interval = config.getint('DEFAULT', 'step_interval')
learning_rate = config.getfloat('DEFAULT', 'learning_rate')
max_seq_length = config.getint('DEFAULT', 'max_seq_length')
max_seq_length_inference = config.getint('DEFAULT', 'max_seq_length_inference', fallback=max_seq_length)
batch_size = config.getint('DEFAULT', 'batch_size')
batch_size_inference = config.getint('DEFAULT', 'batch_size_inference')
model_name_or_path = config.get('DEFAULT', 'model_name_or_path')
dataset_name = config.get('DEFAULT', 'dataset_name')
train_on_both = config.getboolean('DEFAULT', 'train_on_both')
variant_name = config.get('DEFAULT', 'variant_name')
resume_from_checkpoint = config.getboolean('DEFAULT', 'resume_from_checkpoint')
test_at_checkpoint = config.getboolean('DEFAULT', 'test_at_checkpoint')


# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# tokenizer
tokenizer = T5TokenizerFast.from_pretrained(
    model_name_or_path,
    model_max_length=max_seq_length,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# dataset class
class CustomDataset(Dataset):
    def __init__(self, enc_in, enc_tgt):
        self.enc_in  = enc_in
        self.enc_tgt = enc_tgt
    def __len__(self): return len(self.enc_in["input_ids"])
    def __getitem__(self, idx):
        return {
            "input_ids":      self.enc_in ["input_ids"][idx],
            "attention_mask": self.enc_in ["attention_mask"][idx],
            "labels":         self.enc_tgt["input_ids"][idx],
        }


@torch.no_grad()
def perform_inference(model, dl, phase_name="Evaluation", show_examples=True):
    model.eval()
    evaluator = BatchEvaluator()
    all_preds = []  # To store all predictions
    
    # Add debugging lists to collect all outputs
    debug_data = []
    all_true_components = []
    all_pred_components = []
    all_true_relations = []
    all_pred_relations = []
    
    pbar = tqdm(dl, desc=phase_name, unit="batch")
    batch_idx = 0
    
    for batch in pbar:
        # Move all inputs to device
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        
        # Forward pass
        out = model(**batch)
        loss = out.get('loss')
        pbar.set_postfix({'loss': f"{loss:.4f}"})
        
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # Generation with decoding constraints
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_seq_length_inference,
            num_beams=4,
        )
        
        preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        labels = tokenizer.batch_decode(batch["labels"], skip_special_tokens=True)
        
        all_preds.extend(preds) # Collect predictions
        
        # Print examples and collect debug data 
        for i, (t, p) in enumerate(zip(labels, preds)):
            if show_examples and batch_idx == 0 and i < 2:  # Only show first 2 examples from first batch
                message = f"True:{t}\nPred:{p}\n{'-'*80}\n"
                tqdm.write(message)
                with open("log.txt", "a") as f:
                    f.write(message + "\n")
            
            # Debug: Process each example and collect detailed info
            try:
                truth_proc = decode_tanl(t)
                pred_proc = decode_tanl(p)
                
                debug_item = {
                    "batch_idx": batch_idx,
                    "sample_idx": i,
                    "raw_true": t,
                    "raw_pred": p,
                    "true_components": truth_proc[0],
                    "true_relations": truth_proc[1],
                    "pred_components": pred_proc[0],
                    "pred_relations": pred_proc[1],
                    "true_components_count": len(truth_proc[0]),
                    "true_relations_count": len(truth_proc[1]),
                    "pred_components_count": len(pred_proc[0]),
                    "pred_relations_count": len(pred_proc[1])
                }
                debug_data.append(debug_item)
                
                # Collect for overall statistics
                all_true_components.extend(truth_proc[0])
                all_pred_components.extend(pred_proc[0])
                all_true_relations.extend(truth_proc[1])
                all_pred_relations.extend(pred_proc[1])
                
            except Exception as e:
                debug_item = {
                    "batch_idx": batch_idx,
                    "sample_idx": i,
                    "raw_true": t,
                    "raw_pred": p,
                    "error": str(e),
                    "true_components": [],
                    "true_relations": [],
                    "pred_components": [],
                    "pred_relations": []
                }
                debug_data.append(debug_item)
    
        # Evaluation metrics
        proc = [decode_tanl(p) for p in preds]
        truth_proc = [decode_tanl(t) for t in labels]
        
        evaluator.add_batch(
            [x[0] for x in truth_proc],
            [x[1] for x in truth_proc],
            [x[0] for x in proc],
            [x[1] for x in proc]
        )
        
        batch_idx += 1
    
    pbar.close()
    
    # Get evaluation results
    results = evaluator.evaluate()
    
    # Print metrics table to terminal ONLY for Test datasets
    if "Test" in phase_name:
        print_metrics_table(results, phase_name)
    
    # Save debug information (only for detailed analysis)
    if show_examples:
        debug_summary = {
            "phase": phase_name,
            "total_samples": len(debug_data),
            "total_true_components": len(all_true_components),
            "total_pred_components": len(all_pred_components),
            "total_true_relations": len(all_true_relations),
            "total_pred_relations": len(all_pred_relations),
            "unique_true_components": len(set(all_true_components)),
            "unique_pred_components": len(set(all_pred_components)),
            "unique_true_relations": len(set(all_true_relations)),
            "unique_pred_relations": len(set(all_pred_relations)),
            "samples": debug_data[:10]  # Save first 10 for detailed inspection
        }
        
        print(f"\n=== DEBUG SUMMARY for {phase_name} ===")
        print(f"Total samples processed: {len(debug_data)}")
        print(f"True components found: {len(all_true_components)} (unique: {len(set(all_true_components))})")
        print(f"Pred components found: {len(all_pred_components)} (unique: {len(set(all_pred_components))})")
        print(f"True relations found: {len(all_true_relations)} (unique: {len(set(all_true_relations))})")
        print(f"Pred relations found: {len(all_pred_relations)} (unique: {len(set(all_pred_relations))})")
        
        # Print some example relations for debugging
        if all_true_relations:
            print(f"\nSample true relations:")
            for i, rel in enumerate(all_true_relations[:3]):
                print(f"   {i+1}: {rel}")
        
        if all_pred_relations:
            print(f"\nSample predicted relations:")
            for i, rel in enumerate(all_pred_relations[:3]):
                print(f"   {i+1}: {rel}")
        else:
            print("\nNO PREDICTED RELATIONS FOUND - This is why ARI/ARC = 0!")
    
    return results, all_preds


def main():
    # load raw data
    train_js = json.load(open(f"444_ARC_full_extension/train.json"))
    dev_js   = json.load(open(f"444_ARC_full_extension/dev.json"))
    test_js  = json.load(open(f"444_ARC_full_extension/test.json"))

    
    # prepare text inputs and targets
    train_in, train_out = prepare_data(train_js)
    dev_in,   dev_out   = prepare_data(dev_js)
    test_in,  test_out  = prepare_data(test_js)


    if train_on_both:
        train_in  += dev_in
        train_out += dev_out
        

    print(f" Loaded {len(train_in)} train, {len(dev_in)} dev, {len(test_in)} test examples")
    # tokenize
    tr_enc_in  = tokenizer(train_in,  padding=True, truncation=True, return_tensors="pt")
    tr_enc_out = tokenizer(train_out, padding=True, truncation=True, return_tensors="pt")
    dv_enc_in  = tokenizer(dev_in,    padding=True, truncation=True, return_tensors="pt")
    dv_enc_out = tokenizer(dev_out,   padding=True, truncation=True, return_tensors="pt")
    ts_enc_in  = tokenizer(test_in,   padding=True, truncation=True, return_tensors="pt")
    ts_enc_out = tokenizer(test_out,  padding=True, truncation=True, return_tensors="pt")

    # dataloaders
    train_dl = DataLoader(CustomDataset(tr_enc_in,  tr_enc_out), batch_size=batch_size, shuffle=True)
    dev_dl   = DataLoader(CustomDataset(dv_enc_in,  dv_enc_out), batch_size=batch_size_inference, shuffle=False)
    test_dl  = DataLoader(CustomDataset(ts_enc_in,  ts_enc_out), batch_size=batch_size_inference, shuffle=False)


    model_cfg = AutoConfig.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name_or_path,
        config=model_cfg,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(0.0, 1 - step / num_steps)
    )

    # run training + checkpointing
    best_score = -1.0
    out_dir = f"./results/{dataset_name}-{variant_name}-{model_name_or_path}" + \
              f"-steps{num_steps}-BS{batch_size}-seq{max_seq_length}"
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
    
    predictions_file_path = os.path.join(out_dir, "pred.txt")

    if do_train:
        global_step   = 0
        best_score    = -1.0
        best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
        os.makedirs(out_dir, exist_ok=True)

        train_iter = iter(train_dl)           # infinite iterator over batches
        pbar = tqdm(total=num_steps, desc="Training", unit="step")

        print(f"\n🚀 Starting training for {num_steps} steps...")
        print(f"📊 Evaluation interval: every {step_interval} steps")
        print(f"🧪 Test metrics will be printed on terminal at each checkpoint")

        while global_step < num_steps:
            # -------------------- 1. get next batch -----------------------
            try:
                batch = next(train_iter)
            except StopIteration:           # restart dataloader each epoch pass
                train_iter = iter(train_dl)
                batch = next(train_iter)

            # -------------------- 2. move + mask --------------------------
            batch = {k: v.to(device) for k, v in batch.items()}
            batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100

            # -------------------- 3. forward / backward -------------------
            model.train()
            optimizer.zero_grad()
            out  = model(**batch)
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            # -------------------- 4. dev-eval & checkpoint --------------- 
            should_eval = (global_step % step_interval == 0) or (global_step == num_steps)
            if should_eval:
                print(f"\n📈 Evaluating at step {global_step}/{num_steps}")
                
                # Dev evaluation (for model selection, no terminal output)
                val_res, _ = perform_inference(model, dev_dl, f"Dev @ step {global_step}", 
                                               show_examples=True)
                
                comb_f1 = sum(val_res[k] for k in ["ACI_f1", "ACC_f1", "ARI_f1", "ARC_f1"])
                log_print(f"\n[step {global_step}] dev combined F1 = {comb_f1:.4f}")

          
          
                print(f"\n🧪 Testing at step {global_step}")
           
                test_res, test_preds = perform_inference(model, test_dl, f"Test @ step {global_step}", 
                                                         show_examples=True)
                
                # Append the current test predictions to pred.txt
                with open(predictions_file_path, "a", encoding='utf-8') as f:
                    f.write(f"--- Predictions @ Step {global_step} ---\n")
                    for pred in test_preds:
                        f.write(pred + "\n")
                    f.write("\n") 
                
                log_print(f"Test predictions for step {global_step} appended to {predictions_file_path}")
                print(f"📝 Test predictions for step {global_step} appended to {predictions_file_path}")
            
                
         
                log_print(f"\n[step {global_step}] TEST RESULTS:")
                for k, v in test_res.items():
                    log_print(f"   {k:20}: {v:.4f}")
       
                log_print(f"\n[step {global_step}] DEV RESULTS:")
                for k, v in val_res.items():
                    log_print(f"   {k:20}: {v:.4f}")


                if comb_f1 > best_score:          # new best → save
                    best_score = comb_f1
                    if os.path.isdir(best_ckpt_dir):
                        shutil.rmtree(best_ckpt_dir)
                    os.makedirs(best_ckpt_dir, exist_ok=True)

                    model.save_pretrained(best_ckpt_dir, safe_serialization=False)
                    tokenizer.save_pretrained(best_ckpt_dir)
                    torch.save(optimizer.state_dict(), os.path.join(best_ckpt_dir, "optimizer.pt"))
                    torch.save(scheduler.state_dict(), os.path.join(best_ckpt_dir, "scheduler.pt"))

                    log_print(f"     ✓ new BEST checkpoint saved  (F1={best_score:.4f})")
                    print(f"🏆 NEW BEST MODEL SAVED! (Based on Dev F1: {best_score:.4f})")
                    with open(os.path.join(best_ckpt_dir, f"val_results_{global_step}.json"), "w") as fh:
                        json.dump(val_res, fh, indent=4)
    
                    with open(os.path.join(best_ckpt_dir, f"test_results_{global_step}.json"), "w") as fh:
                        json.dump(test_res, fh, indent=4)
                else:
                    log_print("     (no improvement)")
                    print(f"📊 No improvement (best dev F1: {best_score:.4f})")

        pbar.close()

    if do_test:
        print(f"\n🎯 FINAL TESTING...")
        log_print(f"\nTesting best checkpoint at {best_ckpt_dir}\n")

        # 1) rebuild an empty wrapper
        cfg   = AutoConfig.from_pretrained(model_name_or_path)

        best_model  = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path,
            config=model_cfg,
        ).to(device)

        # 2) load the saved weights
        state_path = os.path.join(best_ckpt_dir, "pytorch_model.bin")
        best_model.load_state_dict(
            torch.load(state_path, map_location=device),
            strict=False                    
        )

        # 3) evaluate and get predictions
        test_res, _ = perform_inference(best_model, test_dl, "Final Testing", show_examples=True)

        with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score.json"), "w") as fh:
            json.dump(test_res, fh, indent=4)

    
        
        log_print("\nFinal Test Results:")
        for k, v in test_res.items():
            log_print(f"{k:20}: {v:.4f}")

        print(f"\n🎉 Training and testing completed!")
        print(f"📁 Results saved to: {out_dir}")
        print(f"📝 Checkpoint predictions saved to: {predictions_file_path}")
        print(f"🏆 Best model saved to: {best_ckpt_dir}")


if __name__ == "__main__":
    main()