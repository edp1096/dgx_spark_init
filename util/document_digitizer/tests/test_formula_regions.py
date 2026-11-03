import subprocess
import unittest
from unittest.mock import patch

from document_digitizer.formula_regions import preserve_formula_region


class Image:
    width, height = 1000, 1600
    bounds = None

    def crop(self, bounds):
        self.bounds = bounds
        return self

    def save(self, output, format):
        output.write(b'png fixture')


class Store:
    def save_image(self, image):
        return {'path': 'assets/full-band.png', 'sha256': 'fixture'}


class FormulaRegionTests(unittest.TestCase):
    def block(self):
        return {'bounding_box': {'l': 120, 'r': 330, 't': 368, 'b': 347, 'coord_origin': 'BOTTOMLEFT'}, 'equation_label': ''}

    def test_clipped_ocr_box_does_not_clip_fraction_or_margin_label(self):
        image, block = Image(), self.block()
        # The number in the body of a formula must not become an equation label.
        tsv = b'left\tconf\ttext\n200\t99\t(0.5)\n900\t96\t(4.8)\n'
        with patch('document_digitizer.formula_regions.subprocess.run', return_value=subprocess.CompletedProcess([], 0, tsv)):
            preserve_formula_region(block, image, {'width': 500, 'height': 800}, Store())
        self.assertEqual(image.bounds[0], 0)
        self.assertEqual(image.bounds[2], 1000)
        self.assertLess(image.bounds[1], (800-368)*2)
        self.assertGreater(image.bounds[3], (800-347)*2)
        self.assertEqual(block['equation_label'], '4.8')
        self.assertEqual(block['original_crop'], 'assets/full-band.png')

    def test_label_failure_keeps_original_band_and_explicit_warning(self):
        block = self.block()
        with patch('document_digitizer.formula_regions.subprocess.run', side_effect=subprocess.TimeoutExpired('tesseract',30)):
            preserve_formula_region(block, Image(), {'width':500,'height':800}, Store())
        self.assertEqual(block['equation_label'], '')
        self.assertIn('region_warning', block)
        self.assertEqual(block['original_crop'], 'assets/full-band.png')
