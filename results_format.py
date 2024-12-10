import re


# Example usage:
file_in = "./results/results_pruningcriteria.txt"
file_out = "./results/results_pruningcriteria.txt"

# Read the file content
with open(file_in, 'r') as file:
    content = file.read()

# Replace sequences of multiple spaces with a newline
modified_content = re.sub(r'\s{4,}', '\n', content)

# Rewrite the modified content back to the file
with open(file_out, 'w') as file:
    file.write(modified_content)

print("File has been modified successfully.")