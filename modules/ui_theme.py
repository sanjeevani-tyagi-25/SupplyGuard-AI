"""Green Mist Dark UI design system and reusable glassmorphism components for SupplyGuard AI."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st


PALETTE = {
    "bg": "#06130F",
    "bg_secondary": "#0A1C15",
    "card": "#10271D",
    "elevated": "#153527",
    "accent": "#00E58A",
    "accent_secondary": "#69F0AE",
    "text": "#F0FFF6",
    "muted": "#A5B9AD",
    "border": "rgba(105, 240, 174, 0.16)",
    "critical": "#FF5B69",
    "warning": "#FFB547",
    "success": "#00E58A",
}

KPI_ICONS = {
    "box": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    "rupee": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h12"/><path d="M6 8h12"/><path d="m6 13 8.5 8"/><path d="M6 13h3"/><path d="M9 13c6.667 0 6.667-10 0-10"/></svg>',
    "alert": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "wallet": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12V7H5a2 2 0 0 1 0-4h14v4"/><path d="M3 5v14a2 2 0 0 0 2 2h16v-5"/><path d="M18 12a2 2 0 0 0 0 4h4v-4Z"/></svg>',
    "clock": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "trend": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
}


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --gm-bg: #06130F;
    --gm-bg-2: #0A1C15;
    --gm-card: #10271D;
    --gm-elevated: #153527;
    --gm-accent: #00E58A;
    --gm-accent-2: #69F0AE;
    --gm-text: #F0FFF6;
    --gm-muted: #A5B9AD;
    --gm-border: rgba(105, 240, 174, 0.16);
    --gm-border-strong: rgba(0, 229, 138, 0.36);
    --gm-critical: #FF5B69;
    --gm-warning: #FFB547;
    --gm-shadow: 0 8px 28px rgba(2, 10, 7, 0.55);
    --gm-glow: 0 0 18px rgba(0, 229, 138, 0.14);
}

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--gm-text);
}

.stApp {
    background:
        radial-gradient(ellipse 60% 42% at 15% 0%, rgba(0, 229, 138, 0.10) 0%, transparent 65%),
        radial-gradient(ellipse 50% 38% at 88% 6%, rgba(105, 240, 174, 0.07) 0%, transparent 60%),
        linear-gradient(180deg, var(--gm-bg) 0%, var(--gm-bg-2) 100%);
    color: var(--gm-text);
    overflow-x: clip;
}

/* Remove left sidebar and default Streamlit header chrome */
section[data-testid="stSidebar"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] {
    display: none !important;
}

.main .block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 0.95rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: clamp(1rem, 2vw, 2.2rem) !important;
    padding-right: clamp(1rem, 2vw, 2.2rem) !important;
    max-width: 1680px !important;
    margin: 0 auto !important;
}

h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: var(--gm-text) !important;
    letter-spacing: -0.018em;
    font-weight: 600;
}

p, li, span, label {
    color: var(--gm-text);
}

.stCaption, [data-testid="stCaptionContainer"] p {
    color: var(--gm-muted) !important;
}

@keyframes gmFadeSlide {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
}

.main .block-container > div {
    animation: gmFadeSlide 0.22s ease-out;
}

/* -------------------------------------------------------------------------
   GREEN MIST TRANSLUCENT TOP HORIZONTAL NAVIGATION BAR
   ------------------------------------------------------------------------- */
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) {
    background: rgba(10, 28, 21, 0.84);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--gm-border);
    border-radius: 14px;
    padding: 0.5rem 1rem;
    margin-bottom: 1.15rem;
    box-shadow: var(--gm-shadow), var(--gm-glow);
    align-items: center !important;
    gap: 0.6rem !important;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) > div[data-testid="stColumn"] {
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-width: 0;
}

.sg-brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    white-space: nowrap;
}

.sg-brand-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(0, 229, 138, 0.22), rgba(21, 53, 39, 0.9));
    border: 1px solid rgba(0, 229, 138, 0.45);
    box-shadow: 0 0 12px rgba(0, 229, 138, 0.18);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.sg-brand-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--gm-text);
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.sg-brand-sub {
    font-size: 0.65rem;
    color: var(--gm-muted);
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* 5-Tab Horizontal Radio Navigation */
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadio"] {
    margin: 0 !important;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.28rem !important;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 0.32rem 0.40rem !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
    white-space: nowrap !important;
    position: relative;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"]:hover {
    background: rgba(21, 53, 39, 0.75) !important;
    border-color: rgba(105, 240, 174, 0.25) !important;
    transform: translateY(-1px);
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"] > div > div:first-child {
    display: none !important;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"] p {
    font-size: 0.74rem !important;
    font-weight: 500 !important;
    color: var(--gm-muted) !important;
    margin: 0 !important;
    line-height: 1.25 !important;
    white-space: nowrap !important;
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
}

/* Minimal line icons via CSS mask/data-URI on the 5 tabs */
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(1) label[data-testid="stRadioOption"] p::before,
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(2) label[data-testid="stRadioOption"] p::before,
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(3) label[data-testid="stRadioOption"] p::before,
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(4) label[data-testid="stRadioOption"] p::before,
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(5) label[data-testid="stRadioOption"] p::before {
    content: "";
    width: 14px;
    height: 14px;
    display: inline-block;
    background-color: currentColor;
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    flex-shrink: 0;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(1) label[data-testid="stRadioOption"] p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2'%3E%3Crect x='3' y='3' width='7' height='9' rx='1'/%3E%3Crect x='14' y='3' width='7' height='5' rx='1'/%3E%3Crect x='14' y='12' width='7' height='9' rx='1'/%3E%3Crect x='3' y='16' width='7' height='5' rx='1'/%3E%3C/svg%3E");
}
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(2) label[data-testid="stRadioOption"] p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3C/svg%3E");
}
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(3) label[data-testid="stRadioOption"] p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2'%3E%3Cpath d='M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83'/%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3C/svg%3E");
}
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(4) label[data-testid="stRadioOption"] p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='8' y1='13' x2='16' y2='13'/%3E%3Cline x1='8' y1='17' x2='13' y2='17'/%3E%3C/svg%3E");
}
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] > div:nth-child(5) label[data-testid="stRadioOption"] p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2'%3E%3Cpath d='M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2M7 12h10'/%3E%3C/svg%3E");
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"][data-selected="true"] {
    background: linear-gradient(180deg, rgba(0, 229, 138, 0.16) 0%, rgba(16, 39, 29, 0.9) 100%) !important;
    border-color: rgba(0, 229, 138, 0.45) !important;
    box-shadow: inset 0 -2px 0 var(--gm-accent), 0 0 14px rgba(0, 229, 138, 0.14);
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) label[data-testid="stRadioOption"][data-selected="true"] p {
    color: var(--gm-text) !important;
    font-weight: 600 !important;
}

/* Workspace popover button in navbar */
div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stPopover"] > button {
    background: var(--gm-elevated) !important;
    border: 1px solid var(--gm-border-strong) !important;
    color: var(--gm-text) !important;
    border-radius: 10px !important;
    padding: 0.34rem 0.48rem !important;
    font-size: 0.77rem !important;
    font-weight: 600 !important;
    min-height: 36px !important;
    white-space: nowrap !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stPopover"] > button:hover {
    border-color: var(--gm-accent) !important;
    box-shadow: var(--gm-glow);
}

div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stPopover"] > button * {
    color: var(--gm-text) !important;
    fill: var(--gm-text) !important;
}

@media (max-width: 1180px) {
    div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) {
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 0.55rem !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) > div[data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.sg-navbar-anchor) div[data-testid="stRadioGroup"] {
        justify-content: flex-start !important;
        flex-wrap: wrap !important;
    }
}

/* -------------------------------------------------------------------------
   PAGE HEADER & LIVE STATUS
   ------------------------------------------------------------------------- */
.sg-page-header {
    background: linear-gradient(135deg, rgba(16, 39, 29, 0.90) 0%, rgba(10, 28, 21, 0.92) 100%);
    backdrop-filter: blur(12px);
    border: 1px solid var(--gm-border);
    border-left: 3px solid var(--gm-accent);
    border-radius: 14px;
    padding: 1.05rem 1.35rem;
    margin-bottom: 1.15rem;
    box-shadow: var(--gm-shadow);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.85rem;
}

.sg-page-title {
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--gm-text);
    margin: 0;
    line-height: 1.2;
}

.sg-page-sub {
    font-size: 0.85rem;
    color: var(--gm-muted);
    margin: 0.25rem 0 0 0;
    line-height: 1.4;
}

.sg-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.85rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    white-space: nowrap;
    background: rgba(0, 229, 138, 0.12);
    color: var(--gm-accent-2);
    border: 1px solid rgba(0, 229, 138, 0.35);
    box-shadow: 0 0 10px rgba(0, 229, 138, 0.12);
}

.sg-status-pill.info {
    background: rgba(105, 240, 174, 0.10);
    color: var(--gm-accent-2);
    border-color: rgba(105, 240, 174, 0.32);
}

.sg-status-pill.critical {
    background: rgba(255, 91, 105, 0.12);
    color: #FF8E98;
    border-color: rgba(255, 91, 105, 0.42);
}

.sg-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 6px currentColor;
    display: inline-block;
}

/* -------------------------------------------------------------------------
   RESPONSIVE GLASSMORPHISM KPI GRID
   ------------------------------------------------------------------------- */
.sg-kpi-grid {
    display: grid;
    grid-template-columns: repeat(var(--cols, 6), minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
    align-items: stretch;
}

@media (max-width: 1280px) {
    .sg-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}

@media (max-width: 760px) {
    .sg-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 480px) {
    .sg-kpi-grid { grid-template-columns: 1fr; }
}

.sg-kpi-card {
    background: linear-gradient(160deg, rgba(21, 53, 39, 0.72) 0%, rgba(16, 39, 29, 0.88) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid var(--gm-border);
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    box-shadow: var(--gm-shadow);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 112px;
    min-width: 0;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}

.sg-kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(105, 240, 174, 0.34);
    box-shadow: var(--gm-shadow), var(--gm-glow);
}

.sg-kpi-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.45rem;
    margin-bottom: 0.35rem;
    min-height: 2.05rem;
}

.sg-kpi-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: var(--gm-muted);
    line-height: 1.22;
}

.sg-kpi-icon {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: rgba(0, 229, 138, 0.10);
    border: 1px solid rgba(105, 240, 174, 0.22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.sg-kpi-value {
    font-size: clamp(1.18rem, 1.4vw, 1.48rem);
    font-weight: 700;
    color: var(--gm-text);
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.2;
    word-break: break-word;
}

.sg-kpi-delta {
    font-size: 0.75rem;
    margin-top: 0.42rem;
    color: var(--gm-muted);
    line-height: 1.3;
}

/* -------------------------------------------------------------------------
   SECTION HEADERS, GLASS CARDS, PIPELINE & SPOTLIGHT
   ------------------------------------------------------------------------- */
.sg-section-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--gm-text);
    margin: 0.25rem 0 0.75rem 0;
    padding-bottom: 0.42rem;
    border-bottom: 1px solid var(--gm-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.sg-section-sub {
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--gm-muted);
}

.sg-card {
    background: rgba(16, 39, 29, 0.84);
    backdrop-filter: blur(10px);
    border: 1px solid var(--gm-border);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--gm-shadow);
    transition: border-color 0.18s ease;
}

.sg-card:hover {
    border-color: rgba(105, 240, 174, 0.28);
}

.sg-alert-card {
    background: rgba(16, 39, 29, 0.88);
    border: 1px solid var(--gm-border);
    border-radius: 12px;
    padding: 0.78rem 1rem;
    margin-bottom: 0.55rem;
    box-shadow: var(--gm-shadow);
    transition: transform 0.15s ease, border-color 0.15s ease;
}

.sg-alert-card:hover {
    transform: translateX(2px);
    border-color: rgba(105, 240, 174, 0.28);
}

.sg-crisis-banner {
    background: linear-gradient(135deg, rgba(255, 91, 105, 0.10) 0%, rgba(16, 39, 29, 0.94) 100%);
    border: 1px solid rgba(255, 91, 105, 0.35);
    border-left: 4px solid var(--gm-critical);
    border-radius: 14px;
    padding: 1.05rem 1.3rem;
    margin-bottom: 1.1rem;
    box-shadow: var(--gm-shadow);
}

.sg-agent-hero {
    background: linear-gradient(135deg, rgba(21, 53, 39, 0.92) 0%, rgba(10, 28, 21, 0.95) 100%);
    border: 1px solid rgba(0, 229, 138, 0.30);
    border-left: 4px solid var(--gm-accent);
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1.15rem;
    box-shadow: var(--gm-shadow), var(--gm-glow);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.85rem;
}

.sg-agent-hero-title {
    font-size: 1.34rem;
    font-weight: 700;
    color: var(--gm-text);
    margin: 0;
}

.sg-agent-hero-sub {
    font-size: 0.86rem;
    color: var(--gm-muted);
    margin: 0.25rem 0 0 0;
}

.sg-agent-hero-pill {
    background: rgba(0, 229, 138, 0.14);
    border: 1px solid rgba(0, 229, 138, 0.42);
    color: var(--gm-accent-2);
    padding: 0.36rem 0.85rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    white-space: nowrap;
    box-shadow: 0 0 12px rgba(0, 229, 138, 0.15);
}

/* Visual 9-Stage Agent Pipeline */
.sg-pipeline-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.1rem;
}

@media (max-width: 1024px) {
    .sg-pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 640px) {
    .sg-pipeline-grid { grid-template-columns: 1fr; }
}

.sg-pipe-node {
    background: linear-gradient(155deg, rgba(21, 53, 39, 0.82) 0%, rgba(16, 39, 29, 0.92) 100%);
    border: 1px solid var(--gm-border);
    border-radius: 12px;
    padding: 0.8rem 0.95rem;
    box-shadow: var(--gm-shadow);
    transition: border-color 0.18s ease, transform 0.18s ease;
}

.sg-pipe-node:hover {
    border-color: rgba(0, 229, 138, 0.42);
    transform: translateY(-1px);
}

.sg-pipe-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    margin-bottom: 0.32rem;
}

.sg-pipe-num {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--gm-text);
}

.sg-pipe-badge {
    width: 22px;
    height: 22px;
    border-radius: 6px;
    background: rgba(0, 229, 138, 0.16);
    border: 1px solid rgba(0, 229, 138, 0.48);
    color: var(--gm-accent);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.sg-pipe-glow-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--gm-accent);
    box-shadow: 0 0 8px var(--gm-accent);
    display: inline-block;
}

.sg-pipe-desc {
    font-size: 0.78rem;
    color: var(--gm-muted);
    line-height: 1.38;
}

/* Prominent Final Recommendation Spotlight */
.sg-spotlight-card {
    background: linear-gradient(135deg, rgba(21, 53, 39, 0.96) 0%, rgba(16, 39, 29, 0.95) 100%);
    border: 1px solid rgba(0, 229, 138, 0.42);
    border-left: 4px solid var(--gm-accent);
    border-radius: 14px;
    padding: 1.05rem 1.25rem;
    margin: 0.75rem 0 1.1rem 0;
    box-shadow: var(--gm-shadow), var(--gm-glow);
}

.sg-badge {
    display: inline-block;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    vertical-align: middle;
}

.sg-badge-critical { background: rgba(255, 91, 105, 0.18); color: #FF8E98; border: 1px solid rgba(255, 91, 105, 0.50); }
.sg-badge-high { background: rgba(251, 146, 60, 0.18); color: #FDBA74; border: 1px solid rgba(251, 146, 60, 0.48); }
.sg-badge-low { background: rgba(251, 146, 60, 0.18); color: #FDBA74; border: 1px solid rgba(251, 146, 60, 0.48); }
.sg-badge-orange { background: rgba(251, 146, 60, 0.18); color: #FDBA74; border: 1px solid rgba(251, 146, 60, 0.48); }
.sg-badge-overstock { background: rgba(250, 204, 21, 0.16); color: #FDE047; border: 1px solid rgba(250, 204, 21, 0.45); }
.sg-badge-yellow { background: rgba(250, 204, 21, 0.16); color: #FDE047; border: 1px solid rgba(250, 204, 21, 0.45); }
.sg-badge-blue { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.45); }
.sg-badge-healthy { background: rgba(0, 229, 138, 0.14); color: var(--gm-accent-2); border: 1px solid rgba(0, 229, 138, 0.38); }
.sg-badge-info { background: rgba(105, 240, 174, 0.12); color: var(--gm-accent-2); border: 1px solid rgba(105, 240, 174, 0.32); }

.sg-timeline-item {
    border-left: 2px solid var(--gm-accent);
    padding: 0.3rem 0 0.65rem 0.9rem;
    margin-left: 0.35rem;
}

.sg-mono {
    font-family: 'JetBrains Mono', monospace;
}

/* Consistent dark-glass buttons, tabs, tables, and containers */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.84rem;
    border: 1px solid var(--gm-border-strong);
    background-color: var(--gm-elevated);
    color: var(--gm-text) !important;
    transition: all 0.18s ease;
}

.stButton > button p,
.stDownloadButton > button p,
.stDownloadButton > button span {
    color: var(--gm-text) !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--gm-accent);
    background-color: rgba(0, 229, 138, 0.14);
    color: var(--gm-text);
    box-shadow: var(--gm-glow);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00C978 0%, #00A86B 100%);
    border-color: var(--gm-accent);
    color: #04150E;
    font-weight: 700;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #00E58A 0%, #00C978 100%);
    border-color: var(--gm-accent-2);
    color: #04150E;
    box-shadow: 0 0 18px rgba(0, 229, 138, 0.28);
}

.stButton > button[kind="primary"] p {
    color: #04150E !important;
}

div[data-testid="stDataFrame"] {
    background: var(--gm-card);
    border: 1px solid var(--gm-border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: var(--gm-shadow);
}

div[data-testid="stPlotlyChart"] {
    background: rgba(16, 39, 29, 0.82);
    backdrop-filter: blur(10px);
    border: 1px solid var(--gm-border);
    border-radius: 14px;
    padding: 0.4rem 0.45rem 0.15rem 0.45rem;
    box-shadow: var(--gm-shadow);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(16, 39, 29, 0.78);
    border-color: var(--gm-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--gm-shadow);
}

button[data-baseweb="tab"] {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--gm-muted) !important;
    transition: color 0.15s ease;
}

button[data-baseweb="tab"]:hover {
    color: var(--gm-text) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--gm-accent-2) !important;
    border-bottom-color: var(--gm-accent) !important;
}

div[data-testid="stExpander"] {
    background: rgba(16, 39, 29, 0.82);
    border: 1px solid var(--gm-border);
    border-radius: 12px;
    box-shadow: var(--gm-shadow);
}

div[data-testid="stAlert"] {
    background: rgba(21, 53, 39, 0.78) !important;
    border: 1px solid var(--gm-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--gm-shadow);
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] strong {
    color: var(--gm-text) !important;
}
</style>
"""


def inject_theme() -> None:
    """Inject SupplyGuard AI Green Mist Dark UI CSS."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    status_text: str = "Store Operations Active",
    status_kind: str = "healthy",
) -> None:
    """Render clean glassmorphism page header with live status indicator."""
    pill_cls = f"sg-status-pill {status_kind}" if status_kind in ("info", "critical") else "sg-status-pill"
    st.markdown(
        f"""
        <div class="sg-page-header">
            <div>
                <div class="sg-page-title">{html.escape(title)}</div>
                <div class="sg-page-sub">{html.escape(subtitle)}</div>
            </div>
            <div class="{pill_cls}">
                <span class="sg-dot"></span>
                <span>{html.escape(status_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: List[Dict[str, str]], columns: Optional[int] = None) -> None:
    """Render a responsive, equal-height Green Mist glassmorphism KPI grid."""
    n_cols = columns or min(len(cards), 6)
    items_html = []
    for card in cards:
        label = html.escape(str(card.get("label", "")))
        value = html.escape(str(card.get("value", "")))
        delta = html.escape(str(card.get("delta", "")))
        accent = card.get("accent", "#00E58A")
        icon_key = card.get("icon", "box")
        icon_svg = KPI_ICONS.get(icon_key, KPI_ICONS["box"])
        delta_html = f'<div class="sg-kpi-delta">{delta}</div>' if delta else ""
        items_html.append(
            f'<div class="sg-kpi-card" style="border-top: 2px solid {accent};">'
            f'<div>'
            f'<div class="sg-kpi-top">'
            f'<div class="sg-kpi-label">{label}</div>'
            f'<div class="sg-kpi-icon" style="color:{accent};">{icon_svg}</div>'
            f'</div>'
            f'<div class="sg-kpi-value">{value}</div>'
            f'</div>'
            f'{delta_html}</div>'
        )
    st.markdown(
        f'<div class="sg-kpi-grid" style="--cols:{n_cols};">{"".join(items_html)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "#00E58A", icon: str = "box") -> None:
    """Backward-compatible single KPI card helper."""
    render_kpi_grid([{"label": label, "value": value, "delta": delta, "accent": accent, "icon": icon}], columns=1)


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a consistent section header divider."""
    sub_html = f'<span class="sg-section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="sg-section-title"><span>{html.escape(title)}</span>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_agent_pipeline(stages: List[Dict[str, Any]]) -> None:
    """Render the 9-stage agent workflow as a visual Green Mist pipeline with glowing indicators."""
    nodes = []
    for stg in stages:
        num = f"{int(stg['stage']):02d}"
        name = html.escape(str(stg["name"]))
        status = html.escape(str(stg["status"]))
        summary = html.escape(str(stg["summary"]))
        nodes.append(
            f'<div class="sg-pipe-node">'
            f'<div class="sg-pipe-head">'
            f'<span class="sg-pipe-num"><span class="sg-pipe-badge">{num}</span>{name}</span>'
            f'<span title="{status}" class="sg-pipe-glow-dot"></span>'
            f'</div>'
            f'<div class="sg-pipe-desc">{summary}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="sg-pipeline-grid">{"".join(nodes)}</div>', unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    """Apply consistent Green Mist dark styling to Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(16, 39, 29, 0)",
        plot_bgcolor="rgba(16, 39, 29, 0)",
        height=height,
        autosize=True,
        margin=dict(l=16, r=16, t=62 if title else 28, b=24),
        title=dict(text=title, font=dict(size=13.5, color="#F0FFF6"), x=0.01, y=0.96, yanchor="top") if title else None,
        font=dict(family="Inter, sans-serif", size=11.5, color="#F0FFF6"),
        legend=dict(
            title_text="",
            bgcolor="rgba(10, 28, 21, 0.72)",
            bordercolor="rgba(105, 240, 174, 0.18)",
            borderwidth=1,
            font=dict(size=10.5, color="#F0FFF6"),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=0.99,
        ),
        xaxis=dict(
            gridcolor="rgba(105, 240, 174, 0.09)",
            zerolinecolor="rgba(105, 240, 174, 0.18)",
            automargin=True,
            tickfont=dict(color="#A5B9AD"),
            title_font=dict(color="#F0FFF6", size=12),
        ),
        yaxis=dict(
            gridcolor="rgba(105, 240, 174, 0.09)",
            zerolinecolor="rgba(105, 240, 174, 0.18)",
            automargin=True,
            tickfont=dict(color="#A5B9AD"),
            title_font=dict(color="#F0FFF6", size=12),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color="#A5B9AD", size=10.5),
            title_font=dict(color="#F0FFF6", size=11),
        ),
    )
    return fig
