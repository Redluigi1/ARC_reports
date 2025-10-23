import json
import re

input_path = "train.json"   # 🔹 replace with your actual dataset path
output_path = "train_cleaned.json"

# Load dataset
with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Handle list or dict structure
if isinstance(data, dict) and "data" in data:
    dataset = data["data"]
else:
    dataset = data

corrected = []

for item in dataset:
    paragraph = item["paragraph"]
    # Normalize spaces in paragraph
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    new_components = []
    
    for comp in item.get("components", []):
        span = comp["span"]
        # Normalize spaces in span
        span = re.sub(r"\s+", " ", span).strip()
        
        # Find corrected start and end
        start = paragraph.find(span)
        if start == -1:
            # Case-insensitive match fallback
            start = paragraph.lower().find(span.lower())
        
        if start == -1:
            print(f"⚠️ Span not found in paragraph for id {item.get('id', 'unknown')}: {span}")
            continue
        
        end = start + len(span)
        
        new_comp = comp.copy()
        new_comp["span"] = span
        new_comp["start"] = start
        new_comp["end"] = end
        new_components.append(new_comp)
    
    item["paragraph"] = paragraph
    item["components"] = new_components
    corrected.append(item)

# Save cleaned and fixed dataset
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(corrected, f, indent=2, ensure_ascii=False)

print(f"✅ Fixed dataset saved to {output_path}")
