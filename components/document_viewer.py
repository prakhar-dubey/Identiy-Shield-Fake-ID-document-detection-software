"""Authorized document preview and interactive visual forensic map viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import cv2
import streamlit as st
from PIL import Image

from config.risk_rules import humanize_rule
from services.image_integrity import generate_forensic_visualizations
from utils.image_preprocessing import pil_to_bgr


def _resolve_preview_path(case_obj: Any) -> Optional[Path]:
    doc = case_obj.document
    if not doc:
        return None
    if doc.mime_type == "application/pdf" and doc.storage_path:
        rendered_candidate = Path(doc.storage_path).parent / f"rendered_page_{doc.selected_page}.png"
        if rendered_candidate.exists():
            return rendered_candidate
    if doc.storage_path and Path(doc.storage_path).exists():
        return Path(doc.storage_path)
    return None


def render_document_preview(case_obj: Any, findings: List[Any]) -> None:
    """Display stored document preview and optional integrity region highlights."""
    doc = case_obj.document
    if not doc:
        st.info("Document metadata is unavailable.")
        return

    preview_path = _resolve_preview_path(case_obj)
    if preview_path and preview_path.exists():
        with Image.open(preview_path) as img:
            st.image(img, caption=f"Immutable Source Preview ({doc.original_filename})", use_container_width=True)
    else:
        st.warning("Source document file is no longer present in private storage (or failed validation before storage).")

    with st.expander("Document File Metadata & Integrity Hash"):
        st.write(
            {
                "Original Filename": doc.original_filename,
                "Detected MIME": doc.mime_type,
                "File Size (bytes)": doc.file_size_bytes,
                "Dimensions": f"{doc.width} x {doc.height} px" if doc.width and doc.height else "N/A",
                "Page Selected": f"{doc.selected_page} of {doc.page_count}",
                "SHA-256": doc.sha256_hash,
                "Demo Sample": bool(case_obj.is_demo),
            }
        )

    region_findings = [f for f in findings if f.region_image_path and Path(f.region_image_path).exists()]
    if region_findings:
        with st.expander("Flagged Integrity Regions"):
            for finding in region_findings:
                with Image.open(finding.region_image_path) as reg_img:
                    st.image(
                        reg_img,
                        caption=f"{humanize_rule(finding.rule_id)} ({finding.category})",
                        use_container_width=True,
                    )


def render_visual_forensic_inspector(case_obj: Any) -> None:
    """Render an interactive multi-view visual forensic lab (Original, OCR Boxes, ELA Heatmap, Noise Map)."""
    preview_path = _resolve_preview_path(case_obj)
    if not preview_path or not preview_path.exists():
        st.info("Forensic image maps cannot be rendered because the source image file is unavailable.")
        return

    with Image.open(preview_path) as img:
        orig_bgr = pil_to_bgr(img)

    proc_shape = None
    doc = case_obj.document
    if doc and doc.processed_image_path and Path(doc.processed_image_path).exists():
        proc_bgr = cv2.imread(doc.processed_image_path)
        if proc_bgr is not None:
            proc_shape = (proc_bgr.shape[0], proc_bgr.shape[1])

    ar = case_obj.analysis_result
    ocr_regions = ar.ocr_regions_json if (ar and ar.ocr_regions_json) else []
    maps = generate_forensic_visualizations(orig_bgr, ocr_regions=ocr_regions, processed_shape=proc_shape)

    t_orig, t_ocr, t_ela, t_noise = st.tabs(
        ["Original Document", "OCR Text Overlay", "ELA Compression Heatmap", "Surface Noise Map"]
    )
    with t_orig:
        st.image(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB), caption="Preserved Original Document", use_container_width=True)
    with t_ocr:
        if "ocr_overlay" in maps:
            st.image(
                maps["ocr_overlay"],
                caption="Detected OCR Text Regions (Green >= 70% confidence, Amber < 70%)",
                use_container_width=True,
            )
    with t_ela:
        if "ela_heatmap" in maps:
            st.image(
                maps["ela_heatmap"],
                caption="Error Level Analysis (Bright spots show areas with higher JPEG recompression differences)",
                use_container_width=True,
            )
            st.caption(
                "How to read ELA: Natural documents have uniform brightness across similar backgrounds. "
                "A markedly brighter portrait box or text patch may indicate localized editing."
            )
    with t_noise:
        if "noise_map" in maps:
            st.image(
                maps["noise_map"],
                caption="High-Frequency Surface Noise Residual Map",
                use_container_width=True,
            )
            st.caption(
                "How to read Noise Map: Uniform card paper shows consistent texture; unnaturally smooth or noisy rectangles "
                "around text or faces can indicate erasing or splicing."
            )
