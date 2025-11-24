import pdfplumber

def tables_to_markdown(table_data):
    """
    Converts a list of lists (from pdfplumber) into a Markdown table string.
    """
    if not table_data:
        return ""
    
    # 1. Extract header and rows
    header = table_data[0]
    rows = table_data[1:]
    
    # 2. Clean data (handle None and newlines)
    # We replace newlines in cells with spaces to keep the markdown structure intact
    header = [str(cell).replace("\n", " ") if cell else "" for cell in header]
    clean_rows = []
    for row in rows:
        clean_row = [str(cell).replace("\n", "<br>") if cell else "" for cell in row]
        clean_rows.append(clean_row)

    # 3. Build Markdown string (blank line between rows for readability)
    md_lines = []
    
    # Join header with pipes
    md_lines.append("| " + " | ".join(header) + " |")
    
    # Create separator line (e.g., | --- | --- |)
    separators = ["---"] * len(header)
    md_lines.append("| " + " | ".join(separators) + " |")
    
    # Join rows
    for row in clean_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    
    # Add blank line between each table row to match desired format
    return "\n\n".join(md_lines)

def process_pdf_to_markdown(pdf_path):
    full_markdown = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # 1. Extract tables first to know their locations
            # We use find_tables() to get the bounding boxes
            tables = page.find_tables()
            
            # Create a list of table bounding boxes (top, bottom)
            table_bboxes = [t.bbox for t in tables]
            
            # 2. Extract text, but filter OUT the text inside tables
            # We don't want duplicate text (once as text, once inside the table)
            # pdfplumber doesn't have a native "extract text excluding tables" 
            # so we will define the logic based on vertical positions (y-axis).
            
            # Let's collect all elements (text and tables) with their vertical position
            page_elements = []

            # Add Tables to the list
            for table in tables:
                # Get the actual data
                table_data = table.extract()
                md_table = tables_to_markdown(table_data)
                # (y_position, type, content)
                # We use table.bbox[1] (top) as the sort key
                page_elements.append((table.bbox[1], "table", md_table))

            # Add Text blocks to the list
            # filter() keeps objects OUTSIDE the table bboxes
            # This is a simplified approach. For high precision, we check if words are inside table rects.
            
            def not_inside_tables(obj):
                # Check if object center is within any table bbox
                obj_x = (obj["x0"] + obj["x1"]) / 2
                obj_y = (obj["top"] + obj["bottom"]) / 2
                for bbox in table_bboxes:
                    # bbox is (x0, top, x1, bottom)
                    if (bbox[0] <= obj_x <= bbox[2]) and (bbox[1] <= obj_y <= bbox[3]):
                        return False
                return True

            # Extract text only from outside tables
            text_page = page.filter(not_inside_tables)
            text = text_page.extract_text()
            
            if text:
                # The text might be one giant blob. Ideally, we want to split it 
                # based on where the tables are, but extracting text "around" tables 
                # is tricky. 
                
                # STRATEGY B (Easier for LLM Training):
                # Since standard extract_text() often dumps everything, 
                # a robust way is to use the 'tables' list to essentially 
                # "splice" the document.
                
                # However, pdfplumber's `extract_text_simple` or similar often ignores layout.
                # Let's append the text we found. *Note: strict interleaving requires detailed
                # layout analysis which gets complex. For training data, appending text
                # then checking for table proximity is often enough, OR using the logic below:*
                 
                pass 

            # --- REVISED LOGIC FOR STRICT ORDER ---
            # To get text and tables strictly in order, we can't just bulk extract text.
            # We have to iterate through the objects on the page.
            
            # Sort all words and tables by their vertical 'top' position
            # This is expensive but accurate.
            
            # 1. Get all words
            words = page.extract_words()
            
            # 2. Group words into lines (simple heuristic)
            current_line_top = -1
            lines = []
            current_line = []
            
            for word in words:
                # If word is inside a table, skip it (we handle tables separately)
                cx = (word['x0'] + word['x1']) / 2
                cy = (word['top'] + word['bottom']) / 2
                is_in_table = False
                for bbox in table_bboxes:
                    if bbox[0] < cx < bbox[2] and bbox[1] < cy < bbox[3]:
                        is_in_table = True
                        break
                if is_in_table:
                    continue

                # Group into lines based on tolerance
                if current_line_top == -1 or abs(word['top'] - current_line_top) < 5:
                    current_line.append(word['text'])
                    current_line_top = word['top']
                else:
                    lines.append((current_line_top, " ".join(current_line)))
                    current_line = [word['text']]
                    current_line_top = word['top']
            
            if current_line:
                lines.append((current_line_top, " ".join(current_line)))

            # 3. Add tables to this list of lines
            for table in tables:
                md_table = tables_to_markdown(table.extract())
                lines.append((table.bbox[1], md_table))
            
            # 4. Sort everything by vertical position (top)
            lines.sort(key=lambda x: x[0])
            
            # 5. Construct page output
            for _, content in lines:
                full_markdown += content + "\n\n"
            
            full_markdown += "\n---\n" # Page break marker

    return full_markdown

# --- Usage ---
pdf_path = "RKS_Barang/RKS Pengadaan _ 300.pdf"
md_output = process_pdf_to_markdown(pdf_path)
print(md_output)

# Save to file for training
with open("training_data.md", "w", encoding="utf-8") as f:
    f.write(md_output)