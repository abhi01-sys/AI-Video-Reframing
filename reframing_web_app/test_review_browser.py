"""Optional local Chromium smoke test for scene selection and manual canvas boxes.

Run using Playwright and an installed Chromium browser. Model detection uses a
synthetic cache so the test is repeatable without downloading weights.
"""
import os,socket
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic,sleep
from unittest.mock import patch
import uvicorn
from . import app as web
from .test_review_selection import review_fixture
from .test_semantic import make_video

def main():
    from playwright.sync_api import sync_playwright,expect
    with TemporaryDirectory() as d:
        root=Path(d);video=root/"fixture.mp4";make_video(video)
        weights=root/"fake.pt";weights.write_bytes(b"fixture")
        with socket.socket() as listener,patch.object(web,"MODEL",weights),patch.object(web,"CLIP_MODEL",None),patch.object(web,"get_cache",side_effect=review_fixture):
            listener.bind(("127.0.0.1",0));listener.listen()
            port=listener.getsockname()[1];url=f"http://127.0.0.1:{port}"
            server=uvicorn.Server(uvicorn.Config(web.app,log_level="error"))
            thread=Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True);thread.start()
            end=monotonic()+10
            while not server.started and monotonic()<end:sleep(.05)
            assert server.started,"Test server did not start"
            try:
                with sync_playwright() as pw:
                    kw={"headless":True,"args":["--no-sandbox"]}
                    if os.environ.get("CHROMIUM_PATH"):kw["executable_path"]=os.environ["CHROMIUM_PATH"]
                    browser=pw.chromium.launch(**kw)
                    page=browser.new_page(viewport={"width":1440,"height":950})
                    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
                    page.goto(url+"/review")
                    page.locator("#review-video").set_input_files(video)
                    page.get_by_role("button",name="Analyze video").click()
                    track1=page.get_by_role("button",name="Track 1 · 95%")
                    expect(track1).to_be_visible(timeout=30000);track1.click()
                    expect(page.locator("#scene-progress")).to_have_text("1/2")
                    page.locator("#scenes button").nth(1).click()
                    expect(page.locator("#frame-evidence")).to_have_text("0 tracked boxes",timeout=15000)
                    page.get_by_role("button",name="Draw manual box").click()
                    bounds=page.locator("#frame-canvas").bounding_box()
                    assert bounds is not None
                    # Target blue rectangle on the right in the synthetic fixture.
                    x,y,w,h=[bounds[k] for k in ("x","y","width","height")]
                    page.mouse.move(x+w*100/160,y+h*8/96);page.mouse.down()
                    page.mouse.move(x+w*145/160,y+h*90/96,steps=8);page.mouse.up()
                    expect(page.locator("#scene-progress")).to_have_text("2/2")
                    expect(page.get_by_role("button",name="Render subject crops")).to_be_enabled()
                    if os.environ.get("REVIEW_SCREENSHOT"):page.screenshot(path=os.environ["REVIEW_SCREENSHOT"],full_page=True)
                    page.get_by_role("button",name="Render subject crops").click()
                    expect(page.locator("#result-panel")).to_be_visible(timeout=60000)
                    expect(page.locator("#review-metrics")).to_contain_text("Preserved")
                    assert not errors,errors
                    page.get_by_role("button",name="Clear session and start again").click()
                    expect(page.locator("#upload-panel")).to_be_visible()
                    browser.close()
            finally:
                server.should_exit=True;thread.join(timeout=10)
    print("Browser smoke test passed: upload, scene navigation, track selection, canvas reference, rendering, audio, clear.")
if __name__=="__main__":main()
