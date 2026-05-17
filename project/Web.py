import time
import pandas as pd
import re
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


# -----------------------------
# CONFIG
# -----------------------------
CITIES = {
    "Lehi": "https://www.zillow.com/lehi-ut/",
    "Draper": "https://www.zillow.com/draper-ut/",
    "Sandy": "https://www.zillow.com/sandy-ut/"
}

SCROLL_PAUSE = 2
MAX_SCROLL = 60  # increased for full loading


# -----------------------------
# DRIVER
# -----------------------------
def get_driver():
    options = uc.ChromeOptions()

    # IMPORTANT: headless is disabled (Zillow detection risk)
    # options.add_argument("--headless=new")

    options.add_argument("--window-size=1920,1080")

    driver = uc.Chrome(options=options)
    return driver


# -----------------------------
# SMART SCROLL (KEY FIX)
# -----------------------------
def smart_scroll(driver):
    """
    Scroll until listing count stops increasing by scrolling the last item into view
    """
    last_count = 0
    listings = []
    failed_scrolls = 0

    for i in range(MAX_SCROLL):
        listings = driver.find_elements(
            By.CSS_SELECTOR,
            "article, li[class*='ListItem'], [data-test='property-card']"
        )
        current_count = len(listings)
        print(f"Scroll {i+1}: {current_count} listings")

        # STOP if no new data loads after 3 consecutive failures
        if current_count == last_count and i > 0:
            failed_scrolls += 1
            if failed_scrolls >= 3:
                break
        else:
            failed_scrolls = 0
            
        last_count = current_count

        if current_count > 0:
            try:
                # Scroll exactly to the center of the last element. This perfectly avoids sticky headers/footers
                driver.execute_script("arguments[0].scrollIntoView({behavior: 'smooth', block: 'center'});", listings[-1])
            except:
                pass

        # Give Zillow extra time to load the next chunk of images/data
        time.sleep(3)

    return listings


# -----------------------------
# CLEAN PARSING
# -----------------------------
def parse_listing(text):
    price = None
    bedrooms = None
    bathrooms = None
    sqft = None
    address = None

    # PRICE
    price_match = re.search(r'\$[\d,]+', text)
    if price_match:
        price = float(price_match.group(0).replace("$", "").replace(",", ""))

    # BEDROOMS
    beds_match = re.search(r'(\d+)\s*bds?', text, re.IGNORECASE)
    if beds_match:
        bedrooms = float(beds_match.group(1))

    # BATHROOMS
    baths_match = re.search(r'(\d+(\.\d+)?)\s*ba', text, re.IGNORECASE)
    if baths_match:
        bathrooms = float(baths_match.group(1))

    # SQFT
    sqft_match = re.search(r'([\d,]+)\s*sqft', text, re.IGNORECASE)
    if sqft_match:
        sqft = float(sqft_match.group(1).replace(",", ""))

    # ADDRESS logic (Look for UT and Zip code to ensure full address)
    address_match = re.search(r'([^\n]+UT\s*\d{5})', text)
    if address_match:
        address = address_match.group(1).strip()
    else:
        # Fallback
        lines = text.split("\n")
        for line in lines:
            if "UT" in line:
                address = line.strip()
                break
        if not address and lines:
            address = lines[0]

    return address, bedrooms, bathrooms, sqft, price


# -----------------------------
# SCRAPE CITY
# -----------------------------
def scrape_city(driver, city, base_url):
    print(f"\n🚀 Scraping: {city}")

    all_city_data = []
    seen = set()
    page = 1

    while True:
        if page == 1:
            url = base_url
        else:
            url = f"{base_url}{page}_p/"
            
        print(f"  -> Loading Page {page} ({url})")
        
        driver.get(url)
        time.sleep(5)

        # Smart CAPTCHA Check: Only ask for input if the page fails to load normally
        try:
            WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "article, li[class*='ListItem'], [data-test='property-card']"))
            )
            print("  [Auto] Page loaded successfully, continuing...")
        except:
            input("  ⚠️ CAPTCHA DETECTED (or slow load). Please solve it in the browser, wait for houses to appear, then press ENTER here...")

        listings = smart_scroll(driver)
        
        if len(listings) == 0:
            print(f"No listings found on page {page}. End of results for {city}.")
            break

        page_data = []
        for item in listings:
            try:
                text = item.text.strip()
                if not text:
                    continue

                address, bedrooms, bathrooms, sqft, price = parse_listing(text)

                # Deduplication
                key = (address, price)
                if key in seen:
                    continue
                seen.add(key)

                # Removed incomplete record skip so we get Lots and Land too
                # if not price or not bedrooms or not bathrooms:
                #     continue

                page_data.append({
                    "location": city,
                    "Address of the house": address,
                    "Number bathroom": bathrooms,
                    "Number bedrooms": bedrooms,
                    "Square Footage": sqft,
                    "Backyard: Yes/No": "Unknown",
                    "Price": price
                })

            except:
                continue

        if len(page_data) == 0:
            print(f"No valid new properties parsed on page {page}. Stopping {city} pagination.")
            break
            
        all_city_data.extend(page_data)
        print(f"  ✅ Page {page} scraped: {len(page_data)} new records. Total for {city} so far: {len(all_city_data)}")
        
        page += 1

    return all_city_data


# -----------------------------
# MAIN
# -----------------------------
def main():
    driver = get_driver()
    all_data = []

    for city, url in CITIES.items():
        city_data = scrape_city(driver, city, url)
        all_data.extend(city_data)

    driver.quit()

    df = pd.DataFrame(all_data)

    # Keep all data to get the full 854 records
    # df = df.dropna()

    # Save
    df.to_csv("utah_housing_final.csv", index=False)

    # Summary
    print("\n📊 FINAL SUMMARY")
    print(df["location"].value_counts())
    print("TOTAL RECORDS:", len(df))


if __name__ == "__main__":
    main()