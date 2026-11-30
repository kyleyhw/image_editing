"""Phone navigation (iPhone 14 Pro emulation): open a sample, return to the start screen with the
photos button, open a second photo, reopen the first from *Your photos*, remove one; the top bar's
Export button must fit the screen. Owner's report, 29 November: on an iPhone there was no easy way
back to the start screen after opening a sample.

    uv run python tools/check_phone_nav.py <screenshot dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright  # noqa: E402

from tools.check_editor import CHROMIUM, serve  # noqa: E402

PORT = 8824
WIDTH = 393          # iPhone 14 Pro viewport width in CSS pixels (Playwright's device profile)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    serve(PORT)
    res: dict = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROMIUM, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_context(**pw.devices["iPhone 14 Pro"]).new_page()
        errs: list[str] = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(f"http://127.0.0.1:{PORT}/image_editing/")
        pg.wait_for_function("window.__studio && window.__studio.S.ready", timeout=180_000)
        pg.wait_for_timeout(1500)
        pg.locator("button.sample").nth(0).click()
        pg.wait_for_function("window.__studio.S.id !== null", timeout=120_000)
        pg.wait_for_timeout(2500)
        pg.wait_for_function("window.__studio.S.style === 'kodachrome'", timeout=60_000)   # the sample's own look
        res["sample_opens_with_its_look"] = True
        pg.screenshot(path=str(out / "a_editor.png"))
        bb = pg.locator("#btnExport").bounding_box()
        res["export_fully_visible"] = bb is not None and bb["x"] + bb["width"] <= WIDTH
        res["home_button_visible"] = pg.locator(".home-btn").is_visible()
        pg.locator(".home-btn").tap()
        pg.wait_for_timeout(1500)
        res["home_shows_start"] = pg.evaluate("() => window.__studio.S.id === null") and pg.locator(".welcome").is_visible()
        res["your_photos_listed"] = pg.locator(".your-photos .sample").count() == 1
        pg.screenshot(path=str(out / "b_home.png"))
        pg.locator(".samples:not(.your-photos) button.sample").nth(2).tap()
        pg.wait_for_function("window.__studio.S.id !== null", timeout=120_000)
        pg.wait_for_timeout(2500)
        res["second_photo_opened"] = pg.evaluate("() => window.__studio.S.photos.length") == 2
        pg.locator(".home-btn").tap()
        pg.wait_for_timeout(1500)
        pg.locator(".your-photos .sample").nth(0).tap()
        pg.wait_for_function("window.__studio.S.id !== null", timeout=60_000)
        res["reopened_from_home"] = True
        pg.wait_for_timeout(1500)
        pg.screenshot(path=str(out / "c_reopened.png"))
        pg.locator(".home-btn").tap()
        pg.wait_for_timeout(1000)
        pg.locator(".your-photos .sample-x").nth(0).tap()
        pg.wait_for_timeout(1500)
        res["removed_from_home"] = pg.evaluate("() => window.__studio.S.photos.length") == 1
        res["page_errors"] = errs
        b.close()
    print(res)
    if errs or not all(v for k, v in res.items() if k != "page_errors"):
        raise SystemExit("phone navigation check failed")


if __name__ == "__main__":
    main()
