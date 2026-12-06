"""Self-contained 3D holographic face wireframe scanner widget for Streamlit."""

from __future__ import annotations

import json
from typing import Optional

import streamlit.components.v1 as components

_STATE_PALETTE = {
    "idle": {
        "primary": "#3B82F6",
        "glow": "#22D3EE",
        "badge": "STANDBY // READY",
        "sub": "Start camera to initialize biometric 3D mesh scan",
    },
    "scanning": {
        "primary": "#22D3EE",
        "glow": "#3B82F6",
        "badge": "SCANNING // ACTIVE FIELD",
        "sub": "Sweeping camera frame for frontal facial geometry",
    },
    "detected": {
        "primary": "#22D3EE",
        "glow": "#38BDF8",
        "badge": "FACE LOCK // ANALYZING",
        "sub": "Extracting embeddings & tracking facial landmarks",
    },
    "verified": {
        "primary": "#10B981",
        "glow": "#34D399",
        "badge": "IDENTITY VERIFIED",
        "sub": "Biometric match & verification confirmed",
    },
    "unknown": {
        "primary": "#F59E0B",
        "glow": "#EF4444",
        "badge": "UNKNOWN SUBJECT",
        "sub": "No enrolled match above confidence threshold",
    },
    "liveness_failed": {
        "primary": "#EF4444",
        "glow": "#F59E0B",
        "badge": "LIVENESS REJECTED",
        "sub": "Anti-spoofing verification failed",
    },
}


def render_hologram_scanner(
    state: str = "idle",
    student_name: str = "",
    student_id: Optional[int] = None,
    department: str = "",
    score_text: str = "",
    liveness_text: str = "",
    height: int = 340,
) -> None:
    """Render an interactive 3D holographic wireframe head synced to real recognition state."""
    cfg = _STATE_PALETTE.get(state, _STATE_PALETTE["idle"])
    payload = json.dumps(
        {
            "state": state,
            "primary": cfg["primary"],
            "glow": cfg["glow"],
            "badge": cfg["badge"],
            "sub": liveness_text or cfg["sub"],
            "studentName": student_name,
            "studentId": str(student_id) if student_id is not None else "",
            "department": department,
            "scoreText": score_text,
        }
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #F8FAFC;
          overflow: hidden;
        }}
        .holo-card {{
          position: relative;
          width: 100%;
          height: {height - 4}px;
          border-radius: 16px;
          background:
            radial-gradient(circle at 50% 42%, rgba(34, 211, 238, 0.14), rgba(8, 14, 28, 0.94) 72%),
            rgba(22, 37, 62, 0.85);
          border: 1px solid #26364F;
          overflow: hidden;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          padding: 12px 14px;
        }}
        .holo-top {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          z-index: 2;
        }}
        .holo-badge {{
          display: inline-flex;
          align-items: center;
          gap: 7px;
          padding: 4px 10px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 700;
          letter-spacing: 0.08em;
          background: rgba(8, 14, 28, 0.85);
          border: 1px solid {cfg['primary']};
          color: #F8FAFC;
        }}
        .dot {{
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: {cfg['primary']};
          box-shadow: 0 0 10px {cfg['primary']};
        }}
        .holo-score {{
          font-size: 11px;
          font-weight: 600;
          color: #CBD5E1;
        }}
        canvas {{
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          z-index: 1;
        }}
        .holo-bottom {{
          z-index: 2;
          background: rgba(8, 14, 28, 0.82);
          border: 1px solid #26364F;
          border-radius: 10px;
          padding: 8px 11px;
          backdrop-filter: blur(8px);
        }}
        .holo-title {{
          font-size: 13px;
          font-weight: 700;
          color: #F8FAFC;
        }}
        .holo-sub {{
          font-size: 11.5px;
          color: #CBD5E1;
          margin-top: 2px;
        }}
      </style>
    </head>
    <body>
      <div class="holo-card" id="card">
        <div class="holo-top">
          <span class="holo-badge"><span class="dot"></span><span id="badgeTxt"></span></span>
          <span class="holo-score" id="scoreTxt"></span>
        </div>
        <canvas id="holoCanvas"></canvas>
        <div class="holo-bottom">
          <div class="holo-title" id="titleTxt"></div>
          <div class="holo-sub" id="subTxt"></div>
        </div>
      </div>

      <script>
        const cfg = {payload};
        document.getElementById("badgeTxt").textContent = cfg.badge;
        document.getElementById("scoreTxt").textContent = cfg.scoreText || "3D BIOMETRIC MESH";
        if (cfg.state === "verified" && cfg.studentName) {{
          document.getElementById("titleTxt").textContent =
            cfg.studentName + (cfg.studentId ? "  |  ID #" + cfg.studentId : "");
          document.getElementById("subTxt").textContent =
            (cfg.department ? cfg.department + " — " : "") + cfg.sub;
        }} else {{
          document.getElementById("titleTxt").textContent =
            cfg.state === "unknown" ? "Unregistered Face Alert" :
            cfg.state === "liveness_failed" ? "Verification Rejected" :
            "AI Vision Neural Scanner";
          document.getElementById("subTxt").textContent = cfg.sub;
        }}

        const canvas = document.getElementById("holoCanvas");
        const ctx = canvas.getContext("2d");
        const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        function resize() {{
          const rect = canvas.getBoundingClientRect();
          canvas.width = rect.width * window.devicePixelRatio;
          canvas.height = rect.height * window.devicePixelRatio;
          ctx.setTransform(window.devicePixelRatio, 0, 0, window.devicePixelRatio, 0, 0);
        }}
        resize();
        window.addEventListener("resize", resize);

        // Build 3D facial wireframe nodes (normalized head space)
        const nodes = [];
        const edges = [];

        // Cranial & jawline meridians/latitudes
        const latCount = 7;
        const lonCount = 12;
        for (let i = 0; i <= latCount; i++) {{
          const v = (i / latCount) * Math.PI - Math.PI / 2;
          const y = Math.sin(v) * 1.18;
          const rBase = Math.cos(v);
          // Taper chin slightly at lower latitudes
          const chinTapering = v > 0.3 ? 0.78 : 0.92;
          for (let j = 0; j < lonCount; j++) {{
            const u = (j / lonCount) * Math.PI * 2;
            const x = Math.sin(u) * rBase * chinTapering;
            const z = Math.cos(u) * rBase * 0.85;
            nodes.push([x, y, z]);
          }}
        }}
        for (let i = 0; i < latCount; i++) {{
          for (let j = 0; j < lonCount; j++) {{
            const cur = i * lonCount + j;
            const nextLon = i * lonCount + ((j + 1) % lonCount);
            const nextLat = (i + 1) * lonCount + j;
            edges.push([cur, nextLon]);
            edges.push([cur, nextLat]);
          }}
        }}

        // Facial feature landmarks on front face (+Z)
        function addFeatureLoop(pts, closed) {{
          const start = nodes.length;
          pts.forEach(p => nodes.push(p));
          for (let k = 0; k < pts.length - 1; k++) edges.push([start + k, start + k + 1]);
          if (closed) edges.push([start + pts.length - 1, start]);
        }}
        // Left & right eye sockets
        addFeatureLoop([[-0.42,-0.16,0.80],[-0.26,-0.22,0.85],[-0.14,-0.16,0.84],[-0.26,-0.10,0.83]], true);
        addFeatureLoop([[0.14,-0.16,0.84],[0.26,-0.22,0.85],[0.42,-0.16,0.80],[0.26,-0.10,0.83]], true);
        // Nose bridge & tip
        addFeatureLoop([[0.0,-0.25,0.88],[0.0,0.02,0.99],[-0.11,0.12,0.89],[0.0,0.15,0.95],[0.11,0.12,0.89]], false);
        // Mouth contour
        addFeatureLoop([[-0.24,0.38,0.82],[-0.08,0.34,0.88],[0.08,0.34,0.88],[0.24,0.38,0.82],[0.08,0.45,0.86],[-0.08,0.45,0.86]], true);

        // Floating ambient particles
        const particles = Array.from({{length: 28}}, (_, idx) => ({{
          x: Math.random(),
          y: Math.random(),
          r: 1.0 + (idx % 3) * 0.7,
          vy: -0.0005 - Math.random() * 0.0012,
          alpha: 0.25 + Math.random() * 0.55
        }}));

        let angle = 0.25;
        let scanPhase = 0;

        function project(pt, rotY, rotX, cx, cy, scale) {{
          const [x0, y0, z0] = pt;
          const cy1 = Math.cos(rotY), sy1 = Math.sin(rotY);
          const x1 = x0 * cy1 - z0 * sy1;
          const z1 = x0 * sy1 + z0 * cy1;
          const cx1 = Math.cos(rotX), sx1 = Math.sin(rotX);
          const y2 = y0 * cx1 - z1 * sx1;
          const z2 = y0 * sx1 + z1 * cx1;
          const dist = 3.2;
          const p = dist / (dist - z2);
          return [cx + x1 * scale * p, cy + y2 * scale * p, z2];
        }}

        function draw() {{
          const w = canvas.clientWidth;
          const h = canvas.clientHeight;
          ctx.clearRect(0, 0, w, h);

          const cx = w / 2;
          const cy = h * 0.45;
          const scale = Math.min(w, h) * 0.23;

          // Ambient particles
          particles.forEach(pt => {{
            if (!reducedMotion) {{
              pt.y += pt.vy;
              if (pt.y < 0) pt.y = 1;
            }}
            ctx.beginPath();
            ctx.arc(pt.x * w, pt.y * h, pt.r, 0, Math.PI * 2);
            ctx.fillStyle = cfg.glow;
            ctx.globalAlpha = pt.alpha * 0.55;
            ctx.fill();
          }});
          ctx.globalAlpha = 1;

          // Circular orbital scanning rings
          ctx.save();
          ctx.strokeStyle = cfg.primary;
          ctx.globalAlpha = 0.38;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([6, 6]);
          ctx.beginPath();
          ctx.ellipse(cx, cy, scale * 1.48, scale * 0.42, 0.22, 0, Math.PI * 2);
          ctx.stroke();

          ctx.strokeStyle = cfg.glow;
          ctx.globalAlpha = 0.30;
          ctx.setLineDash([4, 8]);
          ctx.beginPath();
          ctx.ellipse(cx, cy, scale * 1.56, scale * 0.38, -0.26, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();

          // Project wireframe mesh
          const rotY = reducedMotion ? 0.3 : Math.sin(angle * 0.65) * 0.52;
          const rotX = reducedMotion ? 0.05 : Math.cos(angle * 0.4) * 0.08;
          const proj = nodes.map(n => project(n, rotY, rotX, cx, cy, scale));

          ctx.lineWidth = 1.05;
          edges.forEach(([a, b]) => {{
            const pa = proj[a];
            const pb = proj[b];
            const depth = (pa[2] + pb[2]) * 0.5;
            ctx.strokeStyle = depth > 0.2 ? cfg.glow : cfg.primary;
            ctx.globalAlpha = depth > 0 ? 0.72 : 0.22;
            ctx.beginPath();
            ctx.moveTo(pa[0], pa[1]);
            ctx.lineTo(pb[0], pb[1]);
            ctx.stroke();
          }});

          proj.forEach(([px, py, pz]) => {{
            if (pz > 0.05) {{
              ctx.beginPath();
              ctx.arc(px, py, 1.7, 0, Math.PI * 2);
              ctx.fillStyle = cfg.glow;
              ctx.globalAlpha = 0.85;
              ctx.fill();
            }}
          }});
          ctx.globalAlpha = 1;

          // Moving cyan scanning beam across face mesh
          if (cfg.state !== "idle") {{
            const sweepY = cy - scale * 1.25 + ((Math.sin(scanPhase) + 1) * 0.5) * (scale * 2.5);
            const grad = ctx.createLinearGradient(cx - scale * 1.4, sweepY, cx + scale * 1.4, sweepY);
            grad.addColorStop(0, "transparent");
            grad.addColorStop(0.5, cfg.glow);
            grad.addColorStop(1, "transparent");
            ctx.strokeStyle = grad;
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.moveTo(cx - scale * 1.45, sweepY);
            ctx.lineTo(cx + scale * 1.45, sweepY);
            ctx.stroke();
          }}

          if (!reducedMotion) {{
            const speed = cfg.state === "detected" || cfg.state === "scanning" ? 0.045 : 0.02;
            angle += speed;
            scanPhase += 0.06;
            requestAnimationFrame(draw);
          }}
        }}
        draw();
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)
