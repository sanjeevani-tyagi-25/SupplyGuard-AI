"""Browser-compatible Web Audio & Native Desktop Notification helper for SupplyGuard AI.

Synthesizes distinct banking-style chimes purely in-browser via Web Audio API
(no external audio files or network access needed) and deduplicates playback across
Streamlit reruns using parent-window event IDs.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import streamlit.components.v1 as components


def render_notification_audio_bridge(
    sound_enabled: bool,
    queued_sound: Optional[Dict[str, Any]] = None,
    desktop_alerts: Optional[List[Dict[str, Any]]] = None,
    request_desktop_permission: bool = False,
) -> None:
    """Render an invisible HTML/JS bridge that unlocks Web Audio cleanly and plays deduplicated sounds."""
    payload = json.dumps(
        {
            "soundEnabled": bool(sound_enabled),
            "soundEvent": queued_sound,
            "desktopAlerts": desktop_alerts or [],
            "requestDesktopPermission": bool(request_desktop_permission),
        }
    )

    html_code = f"""
    <script>
    (function() {{
        const cfg = {payload};
        const hostWin = window.parent || window;
        const hostDoc = hostWin.document || document;

        if (!hostWin.__sgNotify) {{
            hostWin.__sgNotify = {{
                ctx: null,
                unlocked: false,
                playedSoundIds: new Set(),
                notifiedAlertIds: new Set(),
                ensureCtx: function() {{
                    const AudioCtx = hostWin.AudioContext || hostWin.webkitAudioContext;
                    if (!AudioCtx) return null;
                    if (!this.ctx) {{
                        this.ctx = new AudioCtx();
                    }}
                    if (this.ctx.state === "suspended") {{
                        try {{ this.ctx.resume(); }} catch (e) {{}}
                    }}
                    if (this.ctx.state === "running") {{
                        this.unlocked = true;
                    }}
                    return this.ctx;
                }},
                tone: function(ctx, freq, startOffset, duration, type, gainVal) {{
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    const t0 = ctx.currentTime + startOffset;
                    osc.type = type || "sine";
                    osc.frequency.setValueAtTime(freq, t0);
                    gain.gain.setValueAtTime(0.0001, t0);
                    gain.gain.exponentialRampToValueAtTime(gainVal || 0.18, t0 + 0.015);
                    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(t0);
                    osc.stop(t0 + duration + 0.02);
                }},
                play: function(kind) {{
                    const ctx = this.ensureCtx();
                    if (!ctx) return false;
                    if (kind === "urgent") {{
                        // Sharp dual-pulse urgent retail/banking alert
                        this.tone(ctx, 880, 0.00, 0.14, "triangle", 0.22);
                        this.tone(ctx, 698, 0.16, 0.14, "triangle", 0.20);
                        this.tone(ctx, 988, 0.34, 0.18, "triangle", 0.24);
                        this.tone(ctx, 880, 0.56, 0.20, "triangle", 0.22);
                    }} else if (kind === "normal") {{
                        // Two-note low-stock / informational chime
                        this.tone(ctx, 587.33, 0.00, 0.14, "sine", 0.17);
                        this.tone(ctx, 783.99, 0.15, 0.22, "sine", 0.18);
                    }} else {{
                        // Clean ascending banking confirmation chime (success / test)
                        this.tone(ctx, 523.25, 0.00, 0.11, "sine", 0.16);
                        this.tone(ctx, 659.25, 0.11, 0.11, "sine", 0.16);
                        this.tone(ctx, 783.99, 0.22, 0.22, "sine", 0.18);
                    }}
                    return true;
                }},
            }};

            // Attach once-per-gesture audio unlock on parent document clicks/keys
            const unlockHandler = function() {{
                hostWin.__sgNotify.ensureCtx();
            }};
            hostDoc.addEventListener("pointerdown", unlockHandler, {{ passive: true }});
            hostDoc.addEventListener("keydown", unlockHandler, {{ passive: true }});
        }}

        const mgr = hostWin.__sgNotify;
        if (cfg.soundEnabled) {{
            mgr.ensureCtx();
            if (cfg.soundEvent && cfg.soundEvent.id && !mgr.playedSoundIds.has(cfg.soundEvent.id)) {{
                mgr.playedSoundIds.add(cfg.soundEvent.id);
                // Keep memory bounded
                if (mgr.playedSoundIds.size > 150) {{
                    mgr.playedSoundIds = new Set(Array.from(mgr.playedSoundIds).slice(-60));
                }}
                mgr.play(cfg.soundEvent.kind || "normal");
            }}
        }}

        // Optional Native Browser Desktop Notifications when permitted while app is open
        if ("Notification" in hostWin) {{
            if (cfg.requestDesktopPermission && hostWin.Notification.permission === "default") {{
                try {{ hostWin.Notification.requestPermission(); }} catch (e) {{}}
            }}
            if (hostWin.Notification.permission === "granted" && Array.isArray(cfg.desktopAlerts)) {{
                cfg.desktopAlerts.slice(0, 3).forEach(function(al) {{
                    const key = al.Alert_Key + ":" + al.Updated_At;
                    if (mgr.notifiedAlertIds.has(key)) return;
                    mgr.notifiedAlertIds.add(key);
                    try {{
                        new hostWin.Notification("SupplyGuard AI · " + al.Category, {{
                            body: al.Product_Name + " (" + al.Store_ID + ") — " + (al.Reason || al.Detail_Info),
                            tag: al.Alert_Key,
                        }});
                    }} catch (e) {{}}
                }});
            }}
        }}
    }})();
    </script>
    """
    components.html(html_code, height=0, width=0)
