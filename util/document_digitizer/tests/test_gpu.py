import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from document_digitizer.gpu_engine import pixel_box, structured_regions, table_data, gpu_lease


class GPUContractTests(unittest.TestCase):
    def test_grounding_keeps_order_and_image_coordinates(self):
        p=SimpleNamespace(raw='![title](0,0,500,100)\n# 제목\n\n![image](100,200,900,800)\nA generated description.',regions=None)
        blocks=structured_regions(p,'lighton',(600,800))
        self.assertEqual(blocks[1]['bbox'],[60,160,540,640])
        self.assertEqual(blocks[0]['text'],'# 제목')
        self.assertEqual(blocks[1]['category'],'image')

    def test_invalid_or_unlocated_content_is_not_silently_lost(self):
        for box in ([0,0,1001,900],[0,0,float('nan'),3],[5,5,1,1]):
            with self.assertRaises(ValueError):pixel_box(box,(100,100),True)
        p=SimpleNamespace(raw='unlocated paragraph\n![text](0,0,900,900)\nrest',regions=None)
        with self.assertRaises(ValueError):structured_regions(p,'lighton',(100,100))
        p.raw='[]'
        with self.assertRaises(ValueError):structured_regions(p,'ovis3',(100,100))

    def test_merged_cells_stay_editable_without_overlapping(self):
        data=table_data('<table><tr><th colspan="2">측정</th></tr><tr><td rowspan="2">A</td><td>3.3</td></tr><tr><td>4.7</td></tr></table>')
        self.assertEqual((data['num_rows'],data['num_cols']),(3,2))
        self.assertEqual(data['table_cells'][-1]['start_col_offset_idx'],1)
        self.assertEqual(data['table_cells'][0]['col_span'],2)
        with self.assertRaises(ValueError):table_data('<table><tr><td rowspan="99">bad</td></tr></table>')

    def test_gpu_lease_prevents_second_worker_and_releases(self):
        with TemporaryDirectory() as folder,patch('document_digitizer.gpu_engine.available_memory',return_value=64*1024**3):
            with gpu_lease(folder):
                with self.assertRaises(RuntimeError):
                    with gpu_lease(folder):pass
            with gpu_lease(folder):pass
        with TemporaryDirectory() as folder,patch('document_digitizer.gpu_engine.available_memory',return_value=1):
            with self.assertRaises(RuntimeError):
                with gpu_lease(folder):pass


class GPUDataTests(unittest.TestCase):
    def test_otsl_merged_cells(self):
        from document_digitizer.gpu_engine import otsl_data
        data=otsl_data('<fcel>Title<lcel><nl><fcel>A<fcel>3.30<nl>')
        self.assertEqual(data['table_cells'][0]['col_span'],2)
        self.assertEqual(data['table_cells'][-1]['text'],'3.30')
        with self.assertRaises(ValueError):otsl_data('<ucel><nl>')

    def test_inline_math_survives_html_conversion(self):
        from document_digitizer.gpu_engine import html_text
        self.assertIn(r'$I=\frac{V}{R}$',html_text(r'<p>전류 <math>I=\frac{V}{R}</math>입니다.</p>'))

class GPUPageContractTests(unittest.TestCase):
    def test_original_formula_band_and_table_survive_page_export(self):
        from PIL import Image
        from document_digitizer.gpu_engine import GPUEngine
        from document_digitizer.store import Store
        with TemporaryDirectory() as folder:
            root=Path(folder);pdf=root/'fixture.pdf';Image.new('RGB',(600,800),'white').save(pdf)
            values=[{'bbox':[50,50,950,150],'category':'text','content':r'전류 <math>I=\frac{V}{R}</math>입니다.'},
                    {'bbox':[400,300,550,400],'category':'display_formula','content':r'$$I=\frac{V}{R}$$'},
                    {'bbox':[50,500,950,800],'category':'table','content':'<table><tr><th colspan="2">측정</th></tr><tr><td>A</td><td>3.30</td></tr></table>'}]
            result=SimpleNamespace(raw=json.dumps(values),regions=None,truncated=False,timed_out=False,seconds=1)
            engine=GPUEngine.__new__(GPUEngine);engine.pipeline='structured'
            engine.recognizer=SimpleNamespace(family='ovis3',metadata={'device':'cuda:0'},infer=lambda *a,**k:result)
            store=Store(root/'out');page=engine.extract(pdf,1,store)
            self.assertIn(r'$I=\frac{V}{R}$',page['ordered_blocks'][0]['text'])
            formula=page['ordered_blocks'][1]
            self.assertEqual(formula['latex'],r'I=\frac{V}{R}')
            with Image.open(store.root/formula['original_crop']) as crop, Image.open(store.root/page['original_page']) as original:
                self.assertEqual(crop.width,original.width)
            table=page['ordered_blocks'][2]['table_cells']
            self.assertEqual(table['table_cells'][0]['col_span'],2)
            self.assertEqual(table['table_cells'][-1]['text'],'3.30')
            result.timed_out=True
            with self.assertRaisesRegex(ValueError,'incomplete'):engine.extract(pdf,1,store)

    def test_empty_parse_retains_the_entire_original_as_review_image(self):
        from PIL import Image
        from document_digitizer.gpu_engine import GPUEngine
        from document_digitizer.store import Store
        with TemporaryDirectory() as folder:
            root=Path(folder);pdf=root/'fixture.pdf';Image.new('RGB',(200,300),'white').save(pdf)
            result=SimpleNamespace(raw='[]',regions=None,truncated=False,timed_out=False,seconds=1)
            engine=GPUEngine.__new__(GPUEngine);engine.pipeline='structured'
            engine.recognizer=SimpleNamespace(family='ovis3',metadata={},infer=lambda *a,**k:result)
            page=engine.extract(pdf,1,Store(root/'out'))
            self.assertEqual(page['ordered_blocks'][0]['kind'],'picture')
            self.assertEqual(page['quality'],'needs_review')
            self.assertTrue(any('No regions recognized' in w for w in page['warnings']))

class UnlimitedFormatTests(unittest.TestCase):
    def test_page_provenance_and_coordinates(self):
        from document_digitizer.unlimited_format import parse_pages
        pages=parse_pages('<PAGE><BLOCK>text[0,0,1000,500]<FORK>첫째<PAGE><BLOCK>table[10,20,900,800]<FORK><table></table>',[(100,200),(200,300)])
        self.assertEqual(pages[0][0]['bbox'],[0,0,100,100])
        self.assertEqual(pages[1][0]['bbox'],[2,6,180,240])
        self.assertEqual(pages[0][0]['text'],'첫째')
    def test_missing_pages_and_executable_coordinates_are_rejected(self):
        from document_digitizer.unlimited_format import parse_pages
        with self.assertRaises(ValueError):parse_pages('<PAGE><BLOCK>text[0,0,500,500]<FORK>text',[(100,100),(100,100)])
        with self.assertRaises(ValueError):parse_pages('<PAGE><BLOCK>text[__import__("os"),0,500,500]<FORK>text',[(100,100)])
    def test_llama_special_output_keeps_table_and_removes_terminal_marker(self):
        from document_digitizer.unlimited_format import parse_pages, recognized_text
        table='<table><tr><td>값</td><td>3.30</td></tr></table>'
        raw='<PAGE><BLOCK>table[0,0,1000,500]<FORK>'+table+'<｜end▁of▁sentence｜>\n'
        self.assertEqual(parse_pages(raw,[(100,200)])[0][0]['text'],table)
        self.assertEqual(recognized_text(raw).strip(),table)

    def test_heading_level_is_structure_not_recognized_text(self):
        from document_digitizer.unlimited_format import parse_pages, recognized_text
        raw='<PAGE><BLOCK>title<LEVEL1>[0,0,1000,100]<FORK>문서 제목\n<BLOCK>text[0,100,1000,500]<FORK>본문'
        blocks=parse_pages(raw,[(100,200)])[0]
        self.assertEqual(blocks[0]['category'],'title')
        self.assertEqual(blocks[0]['text'],'문서 제목')
        self.assertNotIn('LEVEL',recognized_text(raw))
        self.assertNotIn('BLOCK',recognized_text(raw))

class PortableStructureTests(unittest.TestCase):
    def test_heading_formula_label_and_empty_region_survive_export(self):
        from PIL import Image
        from document_digitizer.gpu_engine import GPUEngine
        from document_digitizer.unlimited_format import parse_pages
        from document_digitizer.job import run
        raw='<PAGE><BLOCK>title<LEVEL2>[0,0,900,100]<FORK>Chapter\n<BLOCK>equation[300,200,900,300]<FORK>$$Y(x+1)=Y(x)+h \\tag {4.8}$$\n<BLOCK>other[0,400,900,500]<FORK>\n<BLOCK>table[0,600,900,900]<FORK><table><tr><th colspan="2">A &amp; B</th></tr><tr><td>x</td><td>3.3</td></tr></table>'
        def infer(image,**kwargs):
            return SimpleNamespace(raw=raw,regions=parse_pages(raw,[image.size])[0],truncated=False,timed_out=False,seconds=1)
        engine=GPUEngine.__new__(GPUEngine);engine.pipeline='structured';engine.settings={'fixture':'native-output'}
        engine.recognizer=SimpleNamespace(family='unlimited',metadata={},infer=infer)
        with TemporaryDirectory() as folder:
            root=Path(folder);pdf=root/'fixture.pdf';Image.new('RGB',(600,800),'white').save(pdf)
            run(pdf,root/'out',engine)
            page=json.loads((root/'out/pages/000001.json').read_text())
            blocks=page['ordered_blocks']
            self.assertEqual(blocks[0]['heading_level'],2)
            self.assertEqual(blocks[1]['equation_label'],'4.8')
            self.assertEqual(blocks[2]['kind'],'picture')
            output=(root/'out/document.html').read_text()
            self.assertIn('<h2>Chapter</h2>',output)
            self.assertIn('colspan="2">A &amp; B</th>',output)
            self.assertIn('<td rowspan="1" colspan="1">3.3</td>',output)

if __name__=='__main__':unittest.main()
