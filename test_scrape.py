import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time

options = uc.ChromeOptions()
driver = uc.Chrome(options=options)

driver.get("https://www.zillow.com/draper-ut/")
print("Waiting for page to load...")
time.sleep(5)

try:
    WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "article"))
    )
    articles = driver.find_elements(By.CSS_SELECTOR, "article")
    if articles:
        with open("first_article.html", "w") as f:
            f.write(articles[0].get_attribute("outerHTML"))
        print("Saved first article HTML")
except Exception as e:
    print(f"Error: {e}")

driver.quit()
