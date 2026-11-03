"""Docling adapter. Model imports stay out of checkpoint/export-only commands."""
import importlib.metadata
import re
import os
import subprocess


class DoclingEngine:
    def __init__(self, language="en", formula=True, threads=4, ocr_engine="tesseract"):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions, TesseractCliOcrOptions, CodeFormulaVlmOptions, OcrMode
        from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
        from docling.document_converter import DocumentConverter, PdfFormatOption

        self.settings = {"engine": "docling", "version": importlib.metadata.version("docling"),
                         "adapter_version": 4, "core_version": importlib.metadata.version("docling-core"),
                         "language": language, "formula": formula, "threads": threads,
                         "image_scale": 2.0, "ocr_mode": "pdf_aware_layout_regions"}
        self.settings["dependencies"] = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "pillow", "pypdfium2")}
        self.settings["ocr_engine"] = ocr_engine
        if ocr_engine == "tesseract":
            command = os.environ.get("TESSERACT_CMD", "tesseract")
            version = subprocess.run([command, "--version"], check=True, capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
            self.settings["ocr_version"] = version
            aliases = {"en": "eng", "ko": "kor", "ja": "jpn", "zh": "chi_sim", "de": "deu", "fr": "fra", "es": "spa"}
            languages = [aliases.get(part, part) for part in language.split("+")]
            ocr = TesseractCliOcrOptions(lang=languages, mode=OcrMode.PDF_AWARE_LAYOUT_REGIONS, tesseract_cmd=command)
        elif ocr_engine == "rapidocr":
            ocr = RapidOcrOptions(lang=[language], mode=OcrMode.PDF_AWARE_LAYOUT_REGIONS)
        else:
            raise ValueError("unsupported OCR engine")
        options = PdfPipelineOptions(
            do_ocr=True, ocr_options=ocr,
            do_formula_enrichment=formula,
            code_formula_options=CodeFormulaVlmOptions.from_preset("granite_docling"),
            generate_page_images=True, generate_picture_images=True, images_scale=2.0,
            accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=threads))
        self.converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

    def page_count(self, source):
        import pypdfium2
        with pypdfium2.PdfDocument(source) as document:
            return len(document)

    def extract(self, source, number, store):
        from docling_core.types.doc import ContentLayer
        from .formula_regions import preserve_formula_region
        result = self.converter.convert(source, page_range=(number, number), raises_on_error=True)
        status = getattr(result.status, "value", str(result.status))
        if status != "success":
            raise ValueError(f"page {number} extraction did not succeed: {status}")
        doc = result.document
        page = doc.pages[number]
        if page.image is None:
            raise ValueError(f"page {number} original render is missing")
        original = store.save_image(page.image.pil_image)
        assets = {original["path"]: original}
        blocks = []
        warnings = ["Recognized text and reading order require comparison with the original page; OCR may omit or alter content."]
        for item, _ in doc.iterate_items(page_no=number, included_content_layers=set(ContentLayer)):
            provenance = [p for p in getattr(item, "prov", []) if p.page_no == number]
            if not provenance:
                continue
            kind = item.label.value
            text = getattr(item, "text", "")
            orig = getattr(item, "orig", "")
            block = {"stable_id": f"p{number:06d}-{len(blocks)+1:06d}", "kind": kind,
                     "text": text, "original_text": orig, "page_provenance": number,
                     "bounding_box": provenance[0].bbox.model_dump(mode="json")}
            # Preserve every detected region, including equation numbers that
            # formula enrichment can remove from recognized LaTeX.
            image = item.get_image(doc)
            if image is None:
                raise ValueError(f"page {number}: original crop missing for {item.self_ref}")
            asset = store.save_image(image)
            assets[asset["path"]] = asset
            block["original_crop"] = asset["path"]
            if kind == "formula":
                block["latex"] = text
                block["text"] = ""
                match = re.search(r"\(([A-Za-z]?\d+(?:[.\-]\d+)+[A-Za-z]?)\)", orig)
                if not match:
                    match = re.search(r"\(([A-Za-z]?\d+[A-Za-z]?)\)\s*$", orig)
                block["equation_label"] = match.group(1) if match else ""
                if self.settings["ocr_engine"] == "tesseract":
                    asset = preserve_formula_region(block, page.image.pil_image, page.size.model_dump(mode="json"), store,
                                                    os.environ.get("TESSERACT_CMD", "tesseract"), self.settings["language"])
                    assets[asset["path"]] = asset
                    if block.get("region_warning"):
                        warnings.append(block["region_warning"])
                if not block["equation_label"]:
                    warnings.append(f"{block['stable_id']}: equation label is not recognized; consult original crop.")
            if kind == "table":
                block["table_cells"] = item.data.model_dump(mode="json")
            blocks.append(block)
        if not blocks:
            warnings.append("No text or regions recognized; original page is preserved for review.")
        return {"number": number, "size": page.size.model_dump(mode="json"),
                "original_page": original["path"], "ordered_blocks": blocks,
                "assets": list(assets.values()), "quality": "needs_review", "warnings": warnings}
