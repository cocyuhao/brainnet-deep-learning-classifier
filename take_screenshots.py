#!/usr/bin/env python3
"""
正式截图自动化脚本 - 按 screenshot_retake_plan.md 执行
使用 Playwright 对 website 正式系统截图
"""
import subprocess
import socket
import time
import sys
import os
from pathlib import Path

FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
BACKEND_DIR = Path(__file__).parent.parent / "website" / "backend"
FRONTEND_DIR = Path(__file__).parent.parent / "website" / "frontend"

SCREENSHOTS = {
    "system_homepage_v2.png": "/",
    "system_performance_v2.png": "/performance",
    "system_demo_overview_v2.png": "/demo",
    "system_demo_scz_detail_v2.png": "/demo",
    "system_demo_heatmap_v2.png": "/demo",
}


def wait_for_port(port, timeout=60):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return True
        except (socket.error, ConnectionRefusedError):
            time.sleep(1)
    return False


def start_backend():
    print("Starting backend on port 8000...")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=str(BACKEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if not wait_for_port(8000, timeout=30):
        proc.kill()
        raise RuntimeError("Backend failed to start on port 8000")
    print("Backend ready.")
    return proc


def start_frontend():
    print("Starting frontend on port 3000...")
    # Try production start first, fall back to dev
    proc = subprocess.Popen(
        ["npm", "run", "start"],
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=True,
    )
    if not wait_for_port(3000, timeout=60):
        proc.kill()
        # fallback to dev
        print("Production start failed, trying dev server...")
        proc = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=str(FRONTEND_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=True,
        )
        if not wait_for_port(3000, timeout=60):
            proc.kill()
            raise RuntimeError("Frontend failed to start on port 3000")
    print("Frontend ready.")
    return proc


def take_screenshots():
    from playwright.sync_api import sync_playwright

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        # 1. Homepage
        print("Capturing homepage...")
        page.goto("http://localhost:3000/", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.screenshot(path=str(FIGURES_DIR / "system_homepage_v2.png"), full_page=True)
        print("  -> system_homepage_v2.png")

        # 2. Performance page
        print("Capturing performance page...")
        page.goto("http://localhost:3000/performance", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.screenshot(path=str(FIGURES_DIR / "system_performance_v2.png"), full_page=True)
        print("  -> system_performance_v2.png")

        # 3. Demo page - click official screenshot button, wait for both samples
        print("Capturing demo overview...")
        page.goto("http://localhost:3000/demo", wait_until="networkidle")
        page.wait_for_timeout(2000)

        # Click the official screenshot button
        btn = page.locator("text=一键运行正式截图样本")
        if btn.count() > 0:
            btn.first.click()
            print("  Clicked official screenshot button")
            # Wait for results to load (both samples)
            page.wait_for_timeout(8000)
        else:
            print("  WARNING: Official screenshot button not found, proceeding anyway")
            page.wait_for_timeout(3000)

        page.screenshot(path=str(FIGURES_DIR / "system_demo_overview_v2.png"), full_page=True)
        print("  -> system_demo_overview_v2.png")

        # 4. SCZ detail - scroll to SCZ result area
        print("Capturing SCZ mismatch detail...")
        # Look for SCZ result section
        scz_section = page.locator("text=真实标签: SCZ")
        if scz_section.count() > 0:
            scz_section.first.scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
        page.screenshot(path=str(FIGURES_DIR / "system_demo_scz_detail_v2.png"), full_page=False)
        print("  -> system_demo_scz_detail_v2.png")

        # 5. Heatmap - scroll further down
        print("Capturing heatmap...")
        heatmap = page.locator("canvas, img[alt*='热力图'], img[alt*='heatmap'], [class*='heatmap']")
        if heatmap.count() > 0:
            heatmap.first.scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
        else:
            # scroll down 800px from current position
            page.evaluate("window.scrollBy(0, 800)")
            page.wait_for_timeout(1000)
        page.screenshot(path=str(FIGURES_DIR / "system_demo_heatmap_v2.png"), full_page=False)
        print("  -> system_demo_heatmap_v2.png")

        # 6. Diagnose page
        print("Capturing diagnose page...")
        page.goto("http://localhost:3000/diagnose", wait_until="networkidle")
        page.wait_for_timeout(2000)
        page.screenshot(path=str(FIGURES_DIR / "system_diagnose_v2.png"), full_page=True)
        print("  -> system_diagnose_v2.png")

        browser.close()

    print("\nAll screenshots saved to:", FIGURES_DIR)


def main():
    backend_proc = None
    frontend_proc = None

    # Check if servers already running
    backend_running = wait_for_port(8000, timeout=2)
    frontend_running = wait_for_port(3000, timeout=2)

    try:
        if not backend_running:
            backend_proc = start_backend()
        else:
            print("Backend already running on port 8000")

        if not frontend_running:
            frontend_proc = start_frontend()
        else:
            print("Frontend already running on port 3000")

        take_screenshots()

    finally:
        if backend_proc:
            backend_proc.terminate()
            print("Backend stopped.")
        if frontend_proc:
            frontend_proc.terminate()
            print("Frontend stopped.")


if __name__ == "__main__":
    main()
