import sys

print(f"Python Executable: {sys.executable}")

try:
    from weasyprint import HTML
    print("✅ WeasyPrint imported successfully.")
    
    HTML(string="<h1>It Works!</h1>").write_pdf("test_success.pdf")
    print("✅ PDF generated successfully! Check your folder for test_success.pdf")
    
except ImportError as e:
    print(f"❌ IMPORT ERROR: {e}")
    print("Fix: You installed WeasyPrint in the wrong Python environment. Run 'pip install weasyprint' in this exact terminal.")
    
except Exception as e:
    print(f"❌ GTK/OS ERROR: {e}")
    print("Fix: Windows cannot find GTK3. Your PATH environment variable is missing the GTK 'bin' folder.")