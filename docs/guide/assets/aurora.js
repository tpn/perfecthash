// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
// Paint the light once when visual effects are enabled. CSS moves three independent sheets on the compositor.
(() => {
  const sky = document.createElement("div");
  sky.className = "ph-aurora";
  sky.setAttribute("aria-hidden", "true");

  function curtain(hue, color, level, slope, phase, reach) {
    const plane = document.createElement("canvas");
    plane.width = 1600;
    plane.height = 960;
    const ctx = plane.getContext("2d");
    // Fold the bottom edge back on itself so light accumulates at the crests.
    const ray = document.createElement("canvas");
    ray.width = 1;
    ray.height = 256;
    const brush = ray.getContext("2d");
    const fill = brush.createLinearGradient(0, 0, 0, 256);
    fill.addColorStop(0, hue + "00");
    fill.addColorStop(.48, hue + "55");
    fill.addColorStop(.81, color + "ba");
    fill.addColorStop(.91, color + "ff");
    fill.addColorStop(.94, color + "6c");
    fill.addColorStop(1, color + "00");
    brush.fillStyle = fill;
    brush.fillRect(0, 0, 1, 256);
    const {sin, cos} = Math;
    for (let i = 0; i < 4600; ++i) {
      const u = i / 4600;
      const a = u * 18 + phase;
      const x = -180 + 2010 * u + 80 * sin(a) + 11 * sin(2.3 * a);
      const y = level + slope * (u - .5) + 74 * cos(a) + 14 * sin(1.8 * a);
      const pulse = .38 + .16 * sin(7 * a) + .1 * sin(15 * a) + .07 * cos(31 * a);
      const h = reach * (.76 + .22 * sin(2.7 * a) + .35 * pulse);
      ctx.globalAlpha = .34 * pulse * (1 + .3 * sin(.61 * a));
      ctx.setTransform(1, 0, (x - 590) / -1750, 1, x, y);
      ctx.drawImage(ray, 0, -.92 * h, 1.25, h);
      ctx.globalAlpha = .31 * pulse;
      ctx.drawImage(ray, 0, -32, 1.25, 35);
    }
    sky.append(plane);
  }

  function sync() {
    const root = document.documentElement;
    if (root.classList.contains("ph-calm") || root.dataset.phCalm !== "false") {
      sky.replaceChildren();
      sky.remove();
      return;
    }
    if (!sky.isConnected) document.body.prepend(sky);
    if (sky.childElementCount) return;
    curtain("#444ade", "#8960ff", 345, -400, 1.8, 450);
    curtain("#196afd", "#1df5ff", 462, -530, 4.2, 380);
    curtain("#0374ed", "#0affc6", 820, -290, 2.6, 345);
  }
  new MutationObserver(sync).observe(document.documentElement, {attributeFilter: ["data-ph-calm"]});
  sync();

  for (const tbl of document.querySelectorAll("main table.table")) {
    if (tbl.closest("figure.quarto-float-tbl > div[aria-describedby], .callout-body, .ph-table-scroll")) continue;
    const wrap = document.createElement("div");
    wrap.className = "ph-table-scroll";
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.append(tbl);
  }
})();
