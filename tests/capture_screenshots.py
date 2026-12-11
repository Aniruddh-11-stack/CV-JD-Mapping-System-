"""
Capture the README / STAGES.md screenshots of the stage launcher.

    streamlit run stage_launcher.py                     # terminal 1
    python tests/mock_azure_openai.py                   # terminal 2 (or use real Azure)
    python tests/capture_screenshots.py docs/screenshots

Uses headless Chrome via Selenium. Endpoint/key come from SHOT_ENDPOINT /
SHOT_API_KEY (default: the local mock). Runs Stages 4, 1, 2 and 7 on the
sample documents in data/test_docs.
"""
import os
import sys
import time

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

OUT = sys.argv[1]
URL = os.getenv("SHOT_URL", "http://localhost:8501")
ENDPOINT = os.getenv("SHOT_ENDPOINT", "http://127.0.0.1:8765")
API_KEY = os.getenv("SHOT_API_KEY", "demo-key")
os.makedirs(OUT, exist_ok=True)

opts = webdriver.ChromeOptions()
opts.add_argument("--headless=new")
opts.add_argument("--window-size=1500,950")
opts.add_argument("--force-device-scale-factor=1")
opts.add_argument("--hide-scrollbars")
opts.add_argument("--force-dark-mode")
opts.add_argument("--blink-settings=preferredColorScheme=1")  # dark
d = webdriver.Chrome(options=opts)
wait = WebDriverWait(d, 90)


def by_text(text, tag="*"):
    return wait.until(EC.presence_of_element_located(
        (By.XPATH, f"//{tag}[contains(normalize-space(.), {text!r})][not(*[contains(normalize-space(.), {text!r})])]")))


def click_text(text, tag="*"):
    el = by_text(text, tag)
    d.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
    time.sleep(0.3)
    d.execute_script("arguments[0].click();", el)
    time.sleep(1.2)


def fill(label, value):
    el = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, f'input[aria-label="{label}"]')))
    el.click()
    el.send_keys(Keys.CONTROL, "a")
    el.send_keys(value)
    el.send_keys(Keys.ENTER)
    time.sleep(1.0)


def main_scroll_to(text):
    el = by_text(text)
    d.execute_script("arguments[0].scrollIntoView({block:'start'});", el)
    time.sleep(1.0)


def shot(name, height=None):
    d.execute_script("""
      const sb=document.querySelector('[data-testid="stSidebarContent"]'); if(sb) sb.scrollTop=0;
      if(document.activeElement) document.activeElement.blur();""")
    if height:
        d.set_window_size(1500, height)
        time.sleep(1.5)
    d.save_screenshot(os.path.join(OUT, name))
    print("saved", name)
    d.set_window_size(1500, 950)
    time.sleep(0.8)


def wait_text(text, timeout=180):
    WebDriverWait(d, timeout).until(
        lambda drv: text in drv.find_element(By.TAG_NAME, "body").text)


def run_stage(label, n):
    click_text(label)
    wait_text(f"Build & run Stage {n}")
    # make sure the sample toggle is on
    body = d.find_element(By.TAG_NAME, "body").text
    if "sample CVs · " not in body:
        click_text("Use the sample CVs and JDs in data/test_docs")
        wait_text("3 sample CVs")
    btn = by_text(f"Build & run Stage {n}")
    d.execute_script("arguments[0].scrollIntoView({block:'center'});", btn)
    d.execute_script("arguments[0].click();", btn)
    wait_text(f"Results — Stage {n}")
    time.sleep(1.5)


d.get(URL)
wait_text("R&D Stage Launcher")
time.sleep(2)

fill("Endpoint", ENDPOINT)
fill("API key", API_KEY)
click_text("Test Azure OpenAI connection")
wait_text("Connected", 60)
time.sleep(1)

# 1. Landing — stage picker + architecture card (Stage 7 default)
d.execute_script("window.scrollTo(0,0)")
shot("01_stage_picker.png", 1050)

# 2. Stage 4 — architecture card
click_text("Stage 4 — CV → Top-N JDs + weighted confidence score")
wait_text("Build & run Stage 4")
d.execute_script("""for (const sel of ['[data-testid="stMain"]','[data-testid="stAppViewContainer"]','section.main']) {
  const el=document.querySelector(sel); if(el) el.scrollTop=0; } window.scrollTo(0,0);""")
time.sleep(1)
shot("02_stage4_architecture.png", 1050)

# 3. Run stage 4 → results table
run_stage("Stage 4 — CV → Top-N JDs + weighted confidence score", 4)
main_scroll_to("Results — Stage 4")
shot("03_stage4_results.png", 1000)

# 4. Detailed analysis card
main_scroll_to("Detailed analysis")
exp = by_text("Arjun Mehta → Machine Learning Engineer")
d.execute_script("arguments[0].click();", exp)
time.sleep(1.5)
main_scroll_to("Detailed analysis")
shot("04_detailed_analysis.png", 900)

# 5. Run more stages for the comparison
for label, n in [("Stage 1 — Baseline embedding multi-map", 1),
                 ("Stage 2 — GPT analysis + in-memory FAISS", 2),
                 ("Stage 7 — v2 LangGraph multi-agent system (final)", 7)]:
    d.execute_script("window.scrollTo(0,0)")
    run_stage(label, n)
    print("ran stage", n)

# Stage 1 similarity map
click_text("Stage 1 — Baseline embedding multi-map")
main_scroll_to("Results — Stage 1")
shot("05_stage1_similarity_map.png", 1150)

# 6. Compare tab
click_text("Compare stages")
time.sleep(2)
d.execute_script("window.scrollTo(0,0)")
shot("06_compare_stages.png", 900)

# 7. Journey tab
click_text("Architecture journey")
time.sleep(2)
shot("07_architecture_journey.png", 1300)

d.quit()
