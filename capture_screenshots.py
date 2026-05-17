"""Capture screenshots of each tab for README."""
import asyncio
from playwright.async_api import async_playwright

BASE = "http://localhost:8501"
OUT = "assets"

TAB_LABELS = [
    "📊 Dashboard",
    "👥 Matches",
    "➕ Add Patient",
    "📈 Analytics",
    "📅 Trends",
]

OUT_FILES = [
    "01_dashboard.png",
    "02_matches.png",
    "03_add_patient.png",
    "04_analytics.png",
    "05_trends.png",
]

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = await browser.new_page(viewport={"width": 1400, "height": 900})
        await page.goto(BASE, wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(3000)

        for label, out_file in zip(TAB_LABELS, OUT_FILES):
            if label != TAB_LABELS[0]:
                await page.click(f'button:has-text("{label}")', timeout=10000)
                await page.wait_for_timeout(2500)
            await page.screenshot(path=f"{OUT}/{out_file}")
            print(f"✓ {label} → {out_file}")

        await browser.close()
        print(f"\nAll screenshots saved to {OUT}/")

asyncio.run(main())
