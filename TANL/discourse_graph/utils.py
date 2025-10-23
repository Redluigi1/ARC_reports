import re

def tanl_end_to_end(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Create a dictionary to track which component has which relations
    relation_dict = {}
    for relation in relations:
        relation_type = relation['type']
        head = relation['head']
        tail = relation['tail']
        if head not in relation_dict:
            relation_dict[head] = []
        relation_dict[head].append((relation_type, tail))

    # Generate the formatted output
    formatted_output = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

        # Add text before the component span
        formatted_output += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_output += f"[ {component_text} | {comp_type} "

        # Add relations if any
        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_component = next(filter(lambda x: x['id'] == tail, components))
                tail_text = text[tail_component['start']:tail_component['end']]
                formatted_output += f"| {relation_type.capitalize()} = {tail_text} "

        formatted_output += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_output += text[prev_end:]

    target_output = " ".join(formatted_output.split())  # Remove extra spaces

    return target_output


def anl_input(text, components) -> str:

    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Generate the formatted input
    formatted_input = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_start, comp_end = comp['start'], comp['end']

        # Add text before the component span
        formatted_input += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_input += f"[ {component_text} "

        formatted_input += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_input += text[prev_end:]

    target_input = " ".join(formatted_input.split())  # Remove extra spaces

    # print (target_input)
    return target_input


def generate_anl_end_to_end(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Create a dictionary to track which component has which relations
    relation_dict = {}
    for relation in relations:
        relation_type = relation['type']
        head = relation['head']
        tail = relation['tail']
        if head not in relation_dict:
            relation_dict[head] = []
        relation_dict[head].append((relation_type, tail))

    # Generate the formatted output
    formatted_output = ""
    prev_end = 0  # Track the end of the previous span

    for comp in sorted_components:
        comp_index, comp_type, comp_start, comp_end = comp['id'], comp['type'], comp['start'], comp['end']

        # Add text before the component span
        formatted_output += text[prev_end:comp_start]

        component_text = text[comp_start:comp_end]
        formatted_output += f"[ {component_text} | {comp_type} "

        # Add relations if any
        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_component = next(filter(lambda x: x['id'] == tail, components))
                tail_text = text[tail_component['start']:tail_component['end']]
                formatted_output += f"{relation_type} | {tail_text} "

        formatted_output += "]"
        prev_end = comp_end

    # Add any remaining text after the last component
    formatted_output += text[prev_end:]

    target_output = " ".join(formatted_output.split())  # Remove extra spaces

    return target_output

def without_non_arg_text(text, components, relations) -> str:
    # Add IDs to components
    index_counter = 0
    for component in components:
        component['id'] = index_counter
        index_counter += 1

    # Sort components by their start index
    sorted_components = sorted(components, key=lambda x: x['start'])

    # Build a map from each head‐ID to its list of (relation_type, tail_ID)
    relation_dict = {}
    for relation in relations:
        head = relation['head']
        tail = relation['tail']
        relation_type = relation['type']
        relation_dict.setdefault(head, []).append((relation_type, tail))

    # Generate only the bracketed chunks, skipping any text outside components
    bracket_chunks = []
    for comp in sorted_components:
        comp_index = comp['id']
        comp_type = comp['type']
        comp_start = comp['start']
        comp_end = comp['end']

        component_text = text[comp_start:comp_end]
        chunk = f"[ {component_text} | {comp_type}"

        if comp_index in relation_dict:
            for relation_type, tail in relation_dict[comp_index]:
                tail_comp = next(c for c in components if c['id'] == tail)
                tail_text = text[tail_comp['start']:tail_comp['end']]
                chunk += f" {relation_type} | {tail_text}"

        chunk += " ]"
        bracket_chunks.append(chunk)

    # Join them with a space (or any separator you like)
    return " ".join(bracket_chunks)



def prepare_data(dataset):
    input_sentences = []
    target_sentences = []

    for example in dataset:
        input_sen = example["paragraph"]
        # input_sen = anl_input(example["paragraph"], example["components"])
        target_sen = without_non_arg_text(example["paragraph"], example["components"], example["relations"])
        print (target_sen)

        input_sentences.append(input_sen)
        target_sentences.append(target_sen)

    return input_sentences, target_sentences


# # Post-processing the anl structure------------------------------------------------------------

# def decode_tanl(formatted_text):

#     formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)

#     comp_pattern = re.compile(r'\[(.*?)\|(.*?)\]')
    
#     # Find all matches of the component pattern in the formatted text
#     matches = comp_pattern.findall(formatted_text)
    
#     components = []
#     relations = []

#     for match in matches:
#         comp_str = match[0].strip()  # Text inside the brackets
#         comp_type_relations = match[1].strip().split('|')  # Type and relations

#         comp_type = comp_type_relations[0].strip()
#         if (len(comp_type.split(" ")) > 1):
#             comp_type = comp_type.split(" ")[0]
            
#         comp_relations = [rel.strip() for rel in comp_type_relations[1:]]

#         # Store the component details
#         components.append({
#             'span': comp_str,
#             'type': comp_type,
#             'relations': comp_relations
#         })

#     # Create relations based on extracted components and relations
#     for component in components:
#         for rel in component['relations']:
#             rel_match = re.match(r'(\w+)\s*=\s*(.*)', rel) #changed this --1
#             # Match either "supports = X" or "supports | X"
#             #rel_match = re.match(r'(\w+)\s*(?:=|\|)\s*(.*)', rel)

#             if rel_match:
#                 rel_type = rel_match.group(1).strip()
#                 rel_target_span = rel_match.group(2).strip()
                
#                 # Find the target component by span
#                 target_component = next((comp for comp in components if comp['span'] == rel_target_span), None)
#                 if target_component:
#                     relations.append((
#                         (component['span'], component['type']),
#                         rel_type,
#                         (target_component['span'], target_component['type'])
#                     ))

#     component_tuples = [(comp['type'], comp['span']) for comp in components]

#     # print("Extracted components:", component_tuples)
#     # print("Extracted relations:", relations)
#     return component_tuples, relations


# THIS WAS OLDDDDDDDD CODE

def decode_tanl(formatted_text, debug=False):
    if debug:
        print(f"Input text: {formatted_text}")
    
    formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)
    
    # Find all brackets with their contents
    comp_pattern = re.compile(r'\[(.*?)\]')
    matches = comp_pattern.findall(formatted_text)
    
    if debug:
        print(f"Found {len(matches)} bracket matches")
    
    components = []
    relations = []
    
    for i, match in enumerate(matches):
        if debug:
            print(f"Processing match {i}: '{match}'")
        
        # Split by | to get parts
        parts = [part.strip() for part in match.split('|')]
        if debug:
            print(f"  Split into {len(parts)} parts: {parts}")
        
        if len(parts) < 2:
            continue
        
        # First part is always the component text
        comp_text = parts[0].strip()
        # Second part is always the component type
        comp_type = parts[1].strip()
        
        if debug:
            print(f"  Component: text='{comp_text}', type='{comp_type}'")
        
        # Store component
        components.append({
            'span': comp_text,
            'type': comp_type
        })
        
        # Process relations (parts[2:])
        # Each relation should be in format: "relation_type target_text"
        for j in range(2, len(parts)):
            rel_part = parts[j].strip()
            if not rel_part:
                continue
                
            if debug:
                print(f"    Processing relation part: '{rel_part}'")
            
            # Split by first space to get relation type and target
            rel_tokens = rel_part.split(' ', 1)
            if len(rel_tokens) >= 2:
                rel_type = rel_tokens[0].strip()
                target_text = rel_tokens[1].strip()
                
                if debug:
                    print(f"      Relation type: '{rel_type}', Target: '{target_text}'")
                
                # Store relation info with this component for later processing
                if not hasattr(components[-1], 'relations'):
                    components[-1]['relations'] = []
                components[-1]['relations'] = components[-1].get('relations', [])
                components[-1]['relations'].append({
                    'type': rel_type,
                    'target': target_text
                })
            else:
                if debug:
                    print(f"      Could not parse relation: '{rel_part}'")
    
    if debug:
        print(f"Components before relation processing: {len(components)}")
        for comp in components:
            print(f"  {comp}")
    
    # Now create relation tuples by matching targets to components
    for comp in components:
        if 'relations' in comp:
            for rel in comp['relations']:
                rel_type = rel['type']
                target_text = rel['target']
                
                # Find target component by matching text
                target_comp = None
                for candidate in components:
                    if candidate['span'] == target_text:
                        target_comp = candidate
                        break
                
                if target_comp:
                    relation_tuple = (
                        (comp['span'], comp['type']),
                        rel_type,
                        (target_comp['span'], target_comp['type'])
                    )
                    relations.append(relation_tuple)
                    if debug:
                        print(f"  ✓ Created relation: {relation_tuple}")
                else:
                    if debug:
                        print(f"  ✗ Could not find target component for: '{target_text}'")
                        print(f"    Available components: {[c['span'] for c in components]}")
    
    # Create final component tuples
    component_tuples = [(comp['type'], comp['span']) for comp in components]
    
    if debug:
        print(f"Final result:")
        print(f"  Components ({len(component_tuples)}): {component_tuples}")
        print(f"  Relations ({len(relations)}): {relations}")
    
    return component_tuples, relations




def decode_tanl(formatted_text, debug=False):
    if debug:
        print(f"Input text: {formatted_text}")
    
    formatted_text = re.sub(r'\](\W)', r'] \1', formatted_text)
    
    # Find all brackets with their contents
    comp_pattern = re.compile(r'\[(.*?)\]')
    matches = comp_pattern.findall(formatted_text)
    
    if debug:
        print(f"Found {len(matches)} bracket matches")
    
    components = []
    relations = []
    
    for i, match in enumerate(matches):
        if debug:
            print(f"Processing match {i}: '{match}'")
        
        # Split by | to get parts
        parts = [part.strip() for part in match.split('|')]
        if debug:
            print(f"  Split into {len(parts)} parts: {parts}")
        
        if len(parts) < 2:
            continue
        
        # First part is always the component text
        comp_text = parts[0].strip()
        
        # Second part contains type and potentially relation type
        second_part = parts[1].strip()
        
        # Split second part to separate component type from relation type
        second_tokens = second_part.split()
        if len(second_tokens) >= 2:
            # Format: "Premise supports" -> type="Premise", rel_type="supports"
            comp_type = second_tokens[0]
            rel_type = second_tokens[1]
        else:
            # Format: "Claim" -> type="Claim", no relation
            comp_type = second_part
            rel_type = None
        
        if debug:
            print(f"  Component: text='{comp_text}', type='{comp_type}', rel_type='{rel_type}'")
        
        # Store component
        components.append({
            'span': comp_text,
            'type': comp_type
        })
        
        # Process relation if it exists
        if rel_type and len(parts) >= 3:
            target_text = parts[2].strip()
            
            if debug:
                print(f"    Relation: type='{rel_type}', target='{target_text}'")
            
            # Store relation info with this component for later processing
            components[-1]['relations'] = components[-1].get('relations', [])
            components[-1]['relations'].append({
                'type': rel_type,
                'target': target_text
            })
    
    if debug:
        print(f"Components before relation processing: {len(components)}")
        for comp in components:
            print(f"  {comp}")
    
    # Now create relation tuples by matching targets to components
    for comp in components:
        if 'relations' in comp:
            for rel in comp['relations']:
                rel_type = rel['type']
                target_text = rel['target']
                
                # Find target component by matching text
                target_comp = None
                for candidate in components:
                    if candidate['span'] == target_text:
                        target_comp = candidate
                        break
                
                if target_comp:
                    relation_tuple = (
                        (comp['span'], comp['type']),
                        rel_type,
                        (target_comp['span'], target_comp['type'])
                    )
                    relations.append(relation_tuple)
                    if debug:
                        print(f"  ✓ Created relation: {relation_tuple}")
                else:
                    if debug:
                        print(f"  ✗ Could not find target component for: '{target_text}'")
                        print(f"    Available components: {[c['span'] for c in components]}")
    
    # Create final component tuples
    component_tuples = [(comp['type'], comp['span']) for comp in components]
    
    if debug:
        print(f"Final result:")
        print(f"  Components ({len(component_tuples)}): {component_tuples}")
        print(f"  Relations ({len(relations)}): {relations}")
    
    return component_tuples, relations




def test_decode_tanl():

    test_input = "[ maintaining one's cultural identity is a key important rule to help individuals emerge in the new multicultural environments | Premise supports | sustaining the cultural values of immigrants is paramount essential ] [ Take Australia for example, immigrants from varieties of nations have a day called multicultural day where people from each country prepare their food and traditional activities for displaying in the public venues | Premise supports | sustaining the cultural values of immigrants is paramount essential ] [ Many Australians come this day to enjoy the shows, learn about the cultures and admire the diverse values | Premise supports | sustaining the cultural values of immigrants is paramount essential ] [ These feedbacks, in turn, help raise one's pride of their cultures and help people understand each other more | Premise supports | sustaining the cultural values of immigrants is paramount essential ] [ sustaining the cultural values of immigrants is paramount essential | Claim ]"
    
    print("Testing decode_tanl with actual data...")
    components, relations = decode_tanl(test_input, debug=True)
    
    print(f"\nResult:")
    print(f"Components: {len(components)}")
    print(f"Relations: {len(relations)}")
    
    for i, comp in enumerate(components):
        print(f"  Component {i}: {comp}")
    
    for i, rel in enumerate(relations):
        print(f"  Relation {i}: {rel}")

# Run the test
if __name__ == "__main__":
    test_decode_tanl()