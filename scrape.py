import requests # type: ignore
from markdownify import markdownify as md # type: ignore
from bs4 import BeautifulSoup # type: ignore
import os
import time

# Your 6 URLs with a name for each
urls = {
    "menstrual_cycle": "https://www.medicalnewstoday.com/articles/326906",
    "vaginal_discharge": "https://www.medicalnewstoday.com/articles/322232",
    "pms_symptoms": "https://www.healthline.com/health/premenstrual-syndrome",
    "pcos": "https://www.healthline.com/health/polycystic-ovary-disease",
    "first_period": "https://www.healthline.com/health/first-period",
    "womens_health_who": "https://www.who.int/health-topics/women-s-health"
}

# Better headers to avoid access denied
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Create data folder
os.makedirs("data", exist_ok=True)

for name, url in urls.items():
    print(f"Scraping: {name}...")
    
    try:
        response = requests.get(url, headers=headers, timeout=15)
        
        if response.status_code != 200:
            print(f"  ✗ Status code: {response.status_code}")
            continue
        
        # Parse HTML
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Remove noise tags
        for tag in soup(["nav", "footer", "script", "style", 
                         "header", "aside", "form", "button"]):
            tag.decompose()
        
        # Find main content area
        main_content = (
            soup.find("article") or
            soup.find("main") or
            soup.find(class_="content") or
            soup.find(class_="article-body") or
            soup.body
        )
        
        # Convert to markdown
        markdown_text = md(str(main_content), 
                          heading_style="ATX",  # uses # ## ### style headings
                          strip=["img", "a"])   # remove images and links, keep text
        
        # Clean up excessive blank lines
        lines = markdown_text.splitlines()
        clean_lines = []
        prev_blank = False
        for line in lines:
            is_blank = not line.strip()
            if is_blank and prev_blank:
                continue  # skip consecutive blank lines
            clean_lines.append(line)
            prev_blank = is_blank
        
        clean_markdown = "\n".join(clean_lines).strip()
        
        # Save as .md file
        filepath = f"data/{name}.md"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# Source: {url}\n\n")
            f.write(clean_markdown)
        
        print(f"  ✓ Saved {filepath} ({len(clean_markdown)} characters)")
    
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    # Small delay between requests — polite scraping
    time.sleep(2)

print("\nDone! Check your data/ folder.")