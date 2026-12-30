# -*- coding: utf-8 -*-
"""共享工具:字体、指标存取、plotly 离线看板拼装"""
import os
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent

PALETTE = ["#2563EB", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#EC4899", "#0EA5E9"]
PALETTE_MAP = {"0": "#94A3B8", "1": "#EF4444", "churned": "#EF4444", "active": "#10B981"}


def setup_font():
    """注册 Windows 中文字体,避免图表中文乱码"""
    from matplotlib import font_manager
    for fp in [r"C:\Windows\Fonts\msyh.ttc",
               r"C:\Windows\Fonts\msyh.ttf",
               r"C:\Windows\Fonts\simhei.ttf"]:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
                name = font_manager.FontProperties(fname=fp).get_name()
                plt.rcParams["font.sans-serif"] = [name, "SimHei", "Microsoft YaHei"]
                break
            except Exception:
                continue
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 100


def pct(x, n=1):
    return f"{x*100:.{n}f}%"


def fmt_k(x):
    return f"{x/1000:.1f}k" if abs(x) >= 1000 else f"{x:.0f}"


def save_metrics(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, default=float)
    return path


def plotly_dashboard(figs, title, subtitle, out_path, kpi_cards_html=""):
    """把多张 plotly 图拼成单文件离线 HTML 看板(plotly.js 内联,无需联网)"""
    import plotly.io as pio
    _validate_figs(figs)
    js = None
    parts = []
    for fig in figs:
        h = pio.to_html(fig, full_html=False,
                        include_plotlyjs="inline" if js is None else False,
                        default_width="100%", default_height=380)
        if js is None:
            idx = h.find("<div")
            js, h = h[:idx], h[idx:]
        parts.append(h)
    cards = kpi_cards_html or ""
    html = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{title}</title>{js}"
        "<style>"
        "body{font-family:'Microsoft YaHei','Segoe UI',sans-serif;background:#f4f6fb;margin:0;color:#1e293b}"
        "header{background:linear-gradient(120deg,#1e293b,#334155);color:#fff;padding:20px 28px}"
        "header h1{margin:0;font-size:21px}header p{margin:6px 0 0;color:#94a3b8;font-size:12.5px}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:14px;padding:16px 26px}"
        "section{background:#fff;border-radius:10px;box-shadow:0 1px 5px rgba(0,0,0,.09);padding:10px}"
        ".kpis{display:flex;flex-wrap:wrap;gap:12px;padding:14px 26px 0}"
        ".kpis div{background:#fff;border-radius:10px;box-shadow:0 1px 5px rgba(0,0,0,.09);padding:10px 18px;min-width:140px}"
        ".kpis b{display:block;font-size:20px;color:#2563EB}.kpis span{font-size:12px;color:#64748b}"
        "</style></head><body>"
        f"<header><h1>{title}</h1><p>{subtitle}</p></header>"
        f"<div class='kpis'>{cards}</div>"
        "<main>" + "".join(f"<section>{p}</section>" for p in parts) + "</main>"
        "</body></html>"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def _validate_figs(figs):
    if not figs:
        raise ValueError("plotly figs 为空,无法生成看板")


def kpi_cards(items):
    """items: list[(label, value, color)]"""
    return "".join(
        f"<div><span>{label}</span><b style='color:{color}'>{value}</b></div>"
        for label, value, color in items
    )