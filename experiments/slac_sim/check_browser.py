"""Drive the bundled page against the actual local solver in a disposable browser."""

import csv
import os
from http.server import ThreadingHTTPServer
from threading import Thread

import workbench
from playwright.sync_api import expect, sync_playwright


def smoke(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(90000)
    page.goto(workbench.URL)

    def ready():
        expect(page.locator("#calc")).to_contain_text("5 / 5", timeout=90000)
        expect(page.locator("#rows button")).to_have_count(5)
        expect(page.locator("#rows")).not_to_contain_text("计算异常")

    def choose(label):
        page.locator("#presets button", has_text=label).click()
        ready()

    ready()
    expect(page.locator("#verdict")).to_have_text("仿真通过")
    page.click("#play")
    stamp = page.inner_text("#clock")
    page.select_option("#arm", "aubo")
    expect(page.locator("#clock")).to_have_text(stamp)
    page.click("#manual")
    expect(page.locator("#phase")).to_have_text("关节试动", timeout=30000)
    page.click("#task")
    page.click('[data-job="2"]')
    choose("带柄子篮")
    expect(page.locator("#mass_g")).to_have_value("400")
    expect(page.locator("#verdict")).to_have_text("仿真通过")
    page.click('[data-job="3"]')
    choose("停车偏")
    expect(page.locator("#verdict")).to_have_text("未通过")
    page.click("#jump")
    expect(page.locator("#play")).to_have_text("播放")
    correction = page.locator('#fields input[type="number"]').nth(5)
    correction.fill("8")
    correction.press("Enter")
    expect(page.locator("#verdict")).to_have_text("仿真通过", timeout=90000)
    ready()
    with page.expect_download() as capture:
        page.click("#export")
    with capture.value.path().open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 6 and len({len(r) for r in rows}) == 1
    assert all(r[5] == "通过" for r in rows[1:])
    page.click("#distance")
    expect(page.locator("#matrix tr")).to_have_count(16)
    page.locator("#matrix tr").last.locator("button").first.click()
    ready()
    expect(page.locator("#verdict")).to_have_text("未执行")
    expect(page.locator("#play")).to_be_disabled()
    assert not errors, errors


def main():
    workbench.INFO = workbench.setup()
    with ThreadingHTTPServer((workbench.HOST, 0), workbench.Handler) as server:
        workbench.URL = f"http://{workbench.HOST}:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as api:
                browser = api.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("CHROMIUM_PATH"),
                    args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
                )
                try:
                    smoke(browser.new_page(viewport=dict(width=1440, height=900)))
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join()
    print("Browser simulation, corrections and CSV passed.")


if __name__ == "__main__":
    main()
