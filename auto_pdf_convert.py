"""
Automated PDF conversion using Edge browser
"""
import subprocess
import time
from pathlib import Path

html_file = Path('PROJECT_DOCUMENTATION.html').absolute()
pdf_file = Path('PROJECT_DOCUMENTATION.pdf').absolute()

print("🔄 Converting HTML to PDF using Microsoft Edge...")
print(f"📄 Input: {html_file}")
print(f"📄 Output: {pdf_file}")

try:
    # Use Microsoft Edge to print to PDF
    cmd = [
        'msedge.exe',
        '--headless',
        '--disable-gpu',
        f'--print-to-pdf={pdf_file}',
        str(html_file)
    ]
    
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    
    print("\n✅ PDF created successfully!")
    print(f"📍 Location: {pdf_file}")
    
    if pdf_file.exists():
        print(f"📊 File size: {pdf_file.stat().st_size / 1024:.1f} KB")
    
except FileNotFoundError:
    print("\n⚠️ Microsoft Edge not found. Trying alternative method...")
    
    # Try Chrome as alternative
    try:
        cmd = [
            'chrome.exe',
            '--headless',
            '--disable-gpu',
            f'--print-to-pdf={pdf_file}',
            str(html_file)
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        print("\n✅ PDF created successfully using Chrome!")
        print(f"📍 Location: {pdf_file}")
        
    except Exception as e:
        print(f"\n❌ Automatic conversion failed: {e}")
        print("\n📝 Manual conversion steps:")
        print("1. Open PROJECT_DOCUMENTATION.html in your browser")
        print("2. Press Ctrl+P")
        print("3. Choose 'Save as PDF'")
        print("4. Save as PROJECT_DOCUMENTATION.pdf")
        
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\n📝 Manual conversion steps:")
    print("1. Open PROJECT_DOCUMENTATION.html in your browser")
    print("2. Press Ctrl+P")
    print("3. Choose 'Save as PDF'")
    print("4. Save as PROJECT_DOCUMENTATION.pdf")
