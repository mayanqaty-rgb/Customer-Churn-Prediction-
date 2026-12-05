"""
Convert PROJECT_DOCUMENTATION.md to PDF
"""
import markdown2
from pathlib import Path
import sys

# Read the markdown file
md_file = Path('PROJECT_DOCUMENTATION.md')
with open(md_file, 'r', encoding='utf-8') as f:
    md_content = f.read()

# Convert markdown to HTML
html_content = markdown2.markdown(
    md_content,
    extras=['tables', 'fenced-code-blocks', 'code-friendly', 'break-on-newline']
)

# Add CSS styling for better PDF formatting
css_style = """
<style>
    @page {
        size: A4;
        margin: 2cm;
    }
    body {
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 11pt;
        line-height: 1.6;
        color: #333;
    }
    h1 {
        color: #2c3e50;
        border-bottom: 3px solid #3498db;
        padding-bottom: 10px;
        margin-top: 30px;
        page-break-before: always;
    }
    h1:first-of-type {
        page-break-before: avoid;
    }
    h2 {
        color: #34495e;
        border-bottom: 2px solid #95a5a6;
        padding-bottom: 5px;
        margin-top: 25px;
    }
    h3 {
        color: #7f8c8d;
        margin-top: 20px;
    }
    code {
        background-color: #f4f4f4;
        padding: 2px 6px;
        border-radius: 3px;
        font-family: 'Consolas', 'Monaco', monospace;
        font-size: 10pt;
    }
    pre {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 15px;
        overflow-x: auto;
        font-size: 9pt;
    }
    pre code {
        background-color: transparent;
        padding: 0;
    }
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 20px 0;
        font-size: 10pt;
    }
    th, td {
        border: 1px solid #dee2e6;
        padding: 10px;
        text-align: left;
    }
    th {
        background-color: #3498db;
        color: white;
        font-weight: bold;
    }
    tr:nth-child(even) {
        background-color: #f8f9fa;
    }
    ul, ol {
        margin-left: 20px;
    }
    li {
        margin-bottom: 5px;
    }
    blockquote {
        border-left: 4px solid #3498db;
        padding-left: 15px;
        margin-left: 0;
        color: #555;
        font-style: italic;
    }
    .page-break {
        page-break-after: always;
    }
    hr {
        border: none;
        border-top: 2px solid #ecf0f1;
        margin: 30px 0;
    }
</style>
"""

# Create full HTML document
full_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
  <title>Customer Churn Prediction System - Documentation</title>
    {css_style}
</head>
<body>
    {html_content}
</body>
</html>
"""

# Convert to PDF
print("Converting Markdown to HTML...")

output_html = Path('PROJECT_DOCUMENTATION.html')
with open(output_html, 'w', encoding='utf-8') as f:
    f.write(full_html)

print(f"✓ HTML created successfully: {output_html.absolute()}")
print(f"✓ You can open this HTML in your browser and use 'Print to PDF' (Ctrl+P)")
print(f"✓ File size: {output_html.stat().st_size / 1024:.1f} KB")
print("\nTo convert to PDF:")
print("1. Open PROJECT_DOCUMENTATION.html in your browser")
print("2. Press Ctrl+P (Print)")
print("3. Select 'Save as PDF' or 'Microsoft Print to PDF'")
print("4. Save as PROJECT_DOCUMENTATION.pdf")
