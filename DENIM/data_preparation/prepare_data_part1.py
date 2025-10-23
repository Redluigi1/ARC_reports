import json
from transformers import BartTokenizer
import string


def get_data(dataset_type):
    input_file_path = f'./444_ARC_full_extension/{dataset_type}.json'
    output_json_file_path = f'./ARC_part1/arc_{dataset_type}.json'

    # Read the JSON file
    with open(input_file_path, 'r', encoding='utf-8') as file:
        data_list = json.load(file)

    bart_path = "./pretrained_model/bart-base"
    bart_tokenizer = BartTokenizer.from_pretrained(bart_path, add_prefix_space=True)

    # Label mappings remain the same
    ac_label_dict = {'Premise': 'Premise', 
                    'Claim': 'Claim'
    }

    ar_label_dict = {'supports': 'Support',
                    'attacks': 'Attack'
    }

    def is_punctuation(char):
        return char in string.punctuation

    dataset = []
    
    for sample in data_list:
        a_data = {}
        
        # Extract paragraph ID from the sample
        para_id = sample['id']
        a_data['essay_id'] = para_id.split('_')[1] if '_' in para_id else para_id
        a_data['para_id'] = para_id
        
        text = sample['paragraph']
        len_text = len(text)
        
        # Extract components (ACs) and relations (ARs)
        ACs = sample['components']
        ARs = sample['relations']
        
        token_id = 0
        str_id = 0
        para_text = ""
        adu_spans = []
        AC_types = []
        AR_pairs = []
        AR_types = []
        
        # Sort components by start position to process them in order
        ACs_sorted = sorted(ACs, key=lambda x: x['start'])
        
        for i, a_AC in enumerate(ACs_sorted):
            span_s = a_AC['start']
            span_e = a_AC['end']
            
            # Process text before the current component
            if span_s > str_id:
                before_text = text[str_id:span_s]
                if before_text.strip():  # Only process if there's actual content
                    if is_punctuation(before_text[0]):
                        tokens = bart_tokenizer.tokenize(before_text.replace(''', "'").replace(''', "'").replace('"', '"').replace('"', '"').strip(), add_prefix_space=False)
                    else:
                        tokens = bart_tokenizer.tokenize(before_text.replace(''', "'").replace(''', "'").replace('"', '"').replace('"', '"').strip(), add_prefix_space=True)
                    if tokens:  # Only add if tokens exist
                        token_id += len(tokens)
                        para_text += ' '.join(tokens) + ' '
                str_id = span_s
            
            # Process the component text
            component_text = text[span_s:span_e]
            tokens = bart_tokenizer.tokenize(component_text.replace(''', "'").replace(''', "'").replace('"', '"').replace('"', '"').strip(), add_prefix_space=True)
            
            if tokens:  # Only add if tokens exist
                adu_spans.append([token_id, token_id + len(tokens) - 1])
                token_id += len(tokens)
                para_text += ' '.join(tokens) + ' '
            else:
                # Handle empty tokenization - use original component indices
                adu_spans.append([token_id, token_id])
            
            str_id = span_e
            
            # Map the component type
            component_type = a_AC['type']
            if component_type in ac_label_dict:
                AC_types.append(ac_label_dict[component_type])
            else:
                AC_types.append(component_type)  # Keep original if not in mapping
        
        # Process remaining text after all components
        if str_id < len_text:
            remaining_text = text[str_id:]
            if remaining_text.strip():  # Only process if there's actual content
                if is_punctuation(remaining_text[0]):
                    tokens = bart_tokenizer.tokenize(remaining_text.replace(''', "'").replace(''', "'").replace('"', '"').replace('"', '"').strip(), add_prefix_space=False)
                else:
                    tokens = bart_tokenizer.tokenize(remaining_text.replace(''', "'").replace(''', "'").replace('"', '"').replace('"', '"').strip(), add_prefix_space=True)
                if tokens:  # Only add if tokens exist
                    para_text += ' '.join(tokens) + ' '
        
        # Process relations
        for a_AR in ARs:
            ar_src = a_AR['head']  # head component index
            ar_tgt = a_AR['tail']  # tail component index
            AR_pairs.append([ar_src, ar_tgt])
            
            # Map the relation type
            relation_type = a_AR['type']
            if relation_type in ar_label_dict:
                AR_types.append(ar_label_dict[relation_type])
            else:
                AR_types.append(relation_type)  # Keep original if not in mapping
        
        # Store the processed data
        a_data['para_text'] = para_text.strip()
        a_data['adu_spans'] = adu_spans
        a_data['AC_types'] = AC_types
        a_data['AR_pairs'] = AR_pairs
        a_data['AR_types'] = AR_types
        dataset.append(a_data)

    # Apply length constraints and dropping logic
    dropped_list = []
    dropped_ac = 0
    dropped_rel = 0

    max_len_for_bart = 1024 - 2  # <s> </s>
    
    for a_data in dataset:
        para_id = a_data['para_id']
        para_text = a_data['para_text']
        adu_spans = a_data['adu_spans']
        ac_types = a_data['AC_types']
        ac_rel_pairs = a_data['AR_pairs']
        ac_rel_types = a_data['AR_types']
        
        # Store original data
        a_data['orig_para_text'] = para_text
        a_data['orig_adu_spans'] = repr(adu_spans)
        a_data['orig_AC_types'] = repr(ac_types)
        a_data['orig_AR_pairs'] = repr(ac_rel_pairs)
        a_data['orig_AR_types'] = repr(ac_rel_types)
        
        dropped_id = {}
        
        # Check if truncation is needed
        if len(para_text.split(' ')) > max_len_for_bart or len(adu_spans) >= 12:
            exceeded_idx = len(adu_spans)
            
            for i, span in enumerate(adu_spans):
                if span[0] > max_len_for_bart or span[1] > max_len_for_bart or i >= 12:
                    dropped_ac += (len(adu_spans) - i)
                    dropped_id['para_id'] = para_id
                    dropped_id['num_dropped_ac'] = (len(adu_spans) - i)
                    exceeded_idx = i
                    break
            
            # Truncate data
            new_para_text = para_text
            new_adu_spans = adu_spans[:exceeded_idx]
            new_ac_types = ac_types[:exceeded_idx]
            new_ac_rel_pairs = []
            new_ac_rel_types = []

            # Truncate paragraph text to match the last kept span
            if new_adu_spans:
                new_para_text = " ".join(new_para_text.split()[:new_adu_spans[-1][1]+1])
            
            # Filter relations to keep only those between remaining components
            dropped_id['num_dropped_rel'] = 0
            for (pairs, types) in zip(ac_rel_pairs, ac_rel_types):
                if pairs[0] < exceeded_idx and pairs[1] < exceeded_idx:
                    new_ac_rel_pairs.append(pairs)
                    new_ac_rel_types.append(types)
                else:
                    dropped_rel += 1
                    dropped_id['num_dropped_rel'] += 1
            
            # Update data with truncated versions
            a_data['para_text'] = new_para_text
            a_data['adu_spans'] = repr(new_adu_spans)
            a_data['AC_types'] = repr(new_ac_types)
            a_data['AR_pairs'] = repr(new_ac_rel_pairs)
            a_data['AR_types'] = repr(new_ac_rel_types)
            dropped_list.append(dropped_id)
        else:
            # No truncation needed, convert to string representation
            a_data['para_text'] = para_text
            a_data['adu_spans'] = repr(adu_spans)
            a_data['AC_types'] = repr(ac_types)
            a_data['AR_pairs'] = repr(ac_rel_pairs)
            a_data['AR_types'] = repr(ac_rel_types)

    # Save the processed dataset
    with open(output_json_file_path, 'w', encoding='utf-8') as json_file:
        json.dump(dataset, json_file, indent=4, ensure_ascii=False)
    
    # Print statistics
    print(f"Dataset: {dataset_type}")
    print(f"Total samples processed: {len(dataset)}")
    print(f"Total dropped ACs: {dropped_ac}")
    print(f"Total dropped relations: {dropped_rel}")
    print(f"Details of dropped items: {dropped_list}")
    print('\n')


if __name__ == '__main__':
    get_data(dataset_type='train')
    get_data(dataset_type='dev')
    get_data(dataset_type='test')