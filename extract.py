import json

with open("Final_Project_Driver_Drowsiness_Detection (1) (1).ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [cell['source'] for cell in nb['cells'] if cell['cell_type'] == 'code']

with open("script.py", "w", encoding="utf-8") as f:
    for i, cell_lines in enumerate(code_cells):
        f.write(f"\n\n# --- CELL {i} ---\n")
        if isinstance(cell_lines, list):
            f.writelines(cell_lines)
        else:
            f.write(cell_lines)
