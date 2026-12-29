# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Optional localhost browser tests. Install Playwright and its Chromium to run."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from perfecthash.ui.phscope_io import (
    FunctionRecord,
    ModuleRecord,
    ScopeArtifact,
    generate_synthetic_phscope,
)
from perfecthash.ui.server import ScopeLiveServer


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        if not Path(driver.chromium.executable_path).is_file():
            pytest.skip("Playwright Chromium is not installed")
        with driver.chromium.launch(
            args=["--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
        ) as chromium:
            yield chromium


@contextmanager
def _viewer(browser: Any, server: ScopeLiveServer, script: str = "") -> Iterator[Any]:
    with server, browser.new_page(viewport={"width": 1920, "height": 900}) as page:
        errors: list[str] = []
        page.set_default_timeout(10000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda m: errors.append(m.text) if m.type == "error" else None,
        )
        if script:
            page.add_init_script(script)
        with page.expect_response(
            lambda r: "/api/waterfall?" in r.url or "/api/diff?" in r.url
        ):
            assert page.goto(server.url).status == 200
        yield page
        assert not page.inner_text("#notice")
        assert not errors


def _pixels(page: Any, selector: str, renderer: str = "WebGL2") -> None:
    page.wait_for_function("document.querySelector('#engine').textContent !== ''")
    canvas = page.locator(selector)
    assert canvas.get_attribute("data-renderer") == renderer
    # Count distinct RGB triples to rule out a blank background with a cursor.
    error, colors = canvas.evaluate("""canvas => {
          const {width, height} = canvas;
          const gl = canvas.getContext('webgl2');
          let rgba;
          if (gl) {
            rgba = new Uint8Array(width * height * 4);
            gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
          } else {
            rgba = canvas.getContext('2d').getImageData(0, 0, width, height).data;
          }
          return [gl ? gl.getError() : 0, new Set(new Uint32Array(rgba.buffer)).size];
        }""")
    assert error == 0 and colors > 8


def _click_spike(page: Any, selector: str, column: int, width: int) -> None:
    rect = page.locator(selector).bounding_box()
    x = rect["x"] + (column + 0.5) * rect["width"] / width
    page.mouse.click(x, rect["y"] + 8)
    page.locator("#spikes li").first.wait_for()


def test_live_wrap_and_inspect(browser: Any) -> None:
    trace = generate_synthetic_phscope(epochs=2048, functions=160)
    server = ScopeLiveServer(trace, rows=64)
    with _viewer(browser, server) as page:
        page.locator("#spikes li").first.wait_for()
        assert page.get_attribute("html", "data-theme") == "dark"
        rect = page.locator("#waterfall").bounding_box()
        page.mouse.move(rect["x"] + rect["width"] * 0.51, rect["y"] + 8)
        before = int(page.inner_text("#readout").split()[1])
        # The next message wraps the GPU ring to 0.
        server.push_epoch({**trace.counts(0), 159: 123456})
        for i in range(7):
            server.push_epoch(trace.counts(i))
        page.locator(".max", has_text="123.5K").wait_for()
        assert page.get_attribute("body", "data-frames") == "8"
        # The cursor stayed still while the live ring scrolled eight columns.
        assert int(page.inner_text("#readout").split()[1]) == before + 8
        # A click can span several narrow columns. Pick the one under press.
        rect = page.locator("#events").bounding_box()
        x = rect["x"] + 2040.5 * rect["width"] / 2048
        page.mouse.move(x, rect["y"] + 8)
        page.mouse.down()
        page.mouse.move(x - 3, rect["y"] + 8)
        page.mouse.up()
        page.locator("#spikes li").first.wait_for()
        assert page.inner_text("#epoch") == "Epoch 2048"
        assert page.locator("#spikes li").count() == 25
        top = page.inner_text("#spikes li:first-child")
        assert "123456" in top and "Page 0x" in top
        assert page.inner_text("#mode").lower() == "paused"
        _pixels(page, "#waterfall")
        page.click("#theme")
        assert page.get_attribute("html", "data-theme") == "light"
        page.select_option("#palette", "Viridis")
        page.locator("#exposure").press("ArrowLeft")
        page.get_by_text("0.95\N{MULTIPLICATION SIGN}", exact=True).wait_for()
        _pixels(page, "#waterfall")
        with page.expect_download() as download:
            page.click('[data-format="lld"]')
        assert trace.functions[159].symbol in Path(download.value.path()).read_text()


def test_first_hot_activity(browser: Any) -> None:
    trace = generate_synthetic_phscope(epochs=0)
    server = ScopeLiveServer(trace, rows=16)
    with _viewer(browser, server) as page:
        with page.expect_response(lambda r: "grouping=hot" in r.url):
            page.select_option("#grouping", "hot")
        server.push_epoch({255: 1000})
        page.locator(".max", has_text="1K").wait_for()
        page.locator("#waterfall").hover(position={"x": 20, "y": 4})
        assert trace.functions[255].symbol in page.inner_text("#readout")


def test_hot_refresh_during_bulk_load(browser: Any) -> None:
    trace = generate_synthetic_phscope(epochs=1024, functions=64)
    server = ScopeLiveServer(trace, rows=8)
    with _viewer(browser, server) as page:
        page.locator("#spikes li").first.wait_for()

        def hold_snapshot(route: Any) -> None:
            response = route.fetch()
            for _ in range(512):
                server.push_epoch({63: 100000})
            route.fulfill(response=response)

        page.route("**/api/waterfall?*grouping=hot*", hold_snapshot, times=1)
        page.select_option("#grouping", "hot")
        page.get_by_text("1536 epochs", exact=True).wait_for()
        page.locator(".max", has_text="100K").wait_for()
        page.locator("#waterfall").hover(position={"x": 20, "y": 4})
        assert trace.functions[63].symbol in page.inner_text("#readout")


def test_binned_diff(browser: Any) -> None:
    before = generate_synthetic_phscope(epochs=2080, functions=80)
    after = generate_synthetic_phscope(epochs=1600, functions=80, packed=True)
    after.append_epoch({0: 12345})
    after.append_epoch({79: 9999})
    with _viewer(browser, ScopeLiveServer(before, after=after, rows=64)) as page:
        page.locator("#spikes li").first.wait_for()
        page.get_by_text("2080 epochs", exact=True).wait_for()
        assert "→" in page.inner_text("#ratio")
        assert "2 epochs/bin" in page.inner_text("#after .bands")
        assert page.inner_text("#epoch") == "BEFORE · Epoch 1248"
        _pixels(page, "#waterfall")
        _pixels(page, "#after-waterfall")
        _click_spike(page, "#after-events", 480, 1040)
        assert page.inner_text("#epoch") == "AFTER · Epoch 960"
        assert "50000" in page.inner_text("#spikes li:first-child")
        # In bin 800 the hitch is in 1600, but the bottom row peaks in 1601.
        rect = page.locator("#after-waterfall").bounding_box()
        x = rect["x"] + 800.5 * rect["width"] / 1040
        y = rect["y"] + rect["height"] - 1
        page.mouse.move(x, y)
        readout = page.inner_text("#readout")
        assert "Epoch 1601" in readout and "9999 counts" in readout
        page.mouse.click(x, y)
        assert page.inner_text("#epoch") == "AFTER · Epoch 1601"


@pytest.mark.parametrize("fallback", ["RGBA8", "Canvas2D"])
def test_render_fallback(browser: Any, fallback: str) -> None:
    script = "WebGL2RenderingContext.prototype.getExtension = () => null"
    if fallback == "Canvas2D":
        script = """
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(kind, ...args) {
                return kind === 'webgl2' ? null : original.call(this, kind, ...args);
            };
        """
    trace = generate_synthetic_phscope(epochs=80)
    with _viewer(browser, ScopeLiveServer(trace, mode="replay"), script) as page:
        page.locator("#spikes li").first.wait_for()
        page.get_by_text("80 epochs", exact=True).wait_for()
        if fallback == "RGBA8":
            assert page.get_attribute("#waterfall", "data-storage") == "RGBA8"
            _pixels(page, "#waterfall")
        else:
            _pixels(page, "#waterfall", "Canvas2D")


def test_symbol_demangle_selector_and_raw_export(browser: Any) -> None:
    raw_x64 = "?executeFrameDrawList@RendererD3D11@bp@@QEAAXPEAVFrameDrawList@2@@Z"
    raw_ec = "?GetMaterialManager@RendererD3D11@bp@@$$hUEAAPEAVIMaterialManager@2@XZ"
    trace = ScopeArtifact(
        [ModuleRecord(0x140000000, 0x10000, "Falcon BMS.exe")],
        [
            FunctionRecord(0x140001000, 96, 0, raw_x64, cluster_id=0),
            FunctionRecord(0x140002000, 32, 0, raw_ec, cluster_id=1),
        ],
    )
    trace.append_epoch({0: 10, 1: 5})
    trace.append_epoch({0: 5000, 1: 1200}, phase_id=1)

    with _viewer(browser, ScopeLiveServer(trace, mode="replay", rows=2)) as page:
        first_title = page.locator("#spikes li:first-child strong")
        first_title.wait_for()
        # Default mode is Qualified, with full signature + raw symbol in tooltip.
        assert page.input_value("#symbols") == "qualified"
        assert first_title.inner_text() == "bp::RendererD3D11::executeFrameDrawList"
        tip = first_title.get_attribute("title") or ""
        assert "executeFrameDrawList(bp::FrameDrawList*)" in tip
        assert raw_x64 in tip

        page.locator("#waterfall").hover(position={"x": 20, "y": 4})
        assert "bp::RendererD3D11::executeFrameDrawList" in page.inner_text("#readout")

        # Switch to Signature and Raw in place without reloading.
        page.select_option("#symbols", "signature")
        assert (
            first_title.inner_text()
            == "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)"
        )
        assert "executeFrameDrawList(bp::FrameDrawList*)" in page.inner_text("#readout")

        page.select_option("#symbols", "raw")
        assert first_title.inner_text() == raw_x64
        assert raw_x64 in page.inner_text("#readout")

        # Linker order exports remain raw regardless of active display mode.
        page.select_option("#symbols", "qualified")
        with page.expect_download() as download:
            page.click('[data-format="msvc"]')
        exported = Path(download.value.path()).read_text().splitlines()
        assert exported == [raw_x64, raw_ec]
