import io
import json
import unittest
from unittest.mock import patch
from PIL import Image
from document_digitizer.llama_inference import LlamaRecognizer


class LlamaOutputTests(unittest.TestCase):
    def recognizer(self):
        model=LlamaRecognizer.__new__(LlamaRecognizer)
        model.url='http://127.0.0.1:12345';model.repo='fixture';model.revision='fixed'
        return model

    def response(self,text,finish='stop'):
        return io.BytesIO(json.dumps({'choices':[{'finish_reason':finish,'message':{'content':text}}],'usage':{'completion_tokens':20}}).encode())

    def test_native_structure_heading_table_and_equation_are_preserved(self):
        raw='<PAGE><BLOCK>title<LEVEL2>[0,0,900,100]<FORK>제목\n<BLOCK>table[0,200,900,500]<FORK><table><tr><td colspan="2">값</td></tr></table>\n<BLOCK>equation[0,600,900,900]<FORK>$$x=1 \\tag {4.8}$$<｜end▁of▁sentence｜>\n'
        with patch('urllib.request.urlopen',return_value=self.response(raw)) as request:
            result=self.recognizer().infer(Image.new('RGB',(100,200)))
        self.assertEqual(result.regions[0]['heading_level'],2)
        self.assertIn('colspan="2"',result.regions[1]['text'])
        self.assertIn('\\tag {4.8}',result.regions[2]['text'])
        sent=json.loads(request.call_args.args[0].data)
        self.assertFalse(sent['cache_prompt'])
        self.assertEqual(sent['messages'][0]['content'][0]['text'],'<PAGE>')

    def test_truncated_or_unlocated_output_cannot_be_committed(self):
        for raw,finish in [('<PAGE><BLOCK>text[0,0,900,500]<FORK>partial','length'),
                           ('<PAGE>unlocated text','stop'),
                           ('<PAGE><BLOCK>text[0,0,900,500]<FORK>one<PAGE>','stop')]:
            with patch('urllib.request.urlopen',return_value=self.response(raw,finish)):
                with self.assertRaises(ValueError):self.recognizer().infer(Image.new('RGB',(100,200)))

    def test_empty_page_is_preserved_as_review_image(self):
        with patch('urllib.request.urlopen',return_value=self.response('<PAGE><｜end▁of▁sentence｜>')):
            result=self.recognizer().infer(Image.new('RGB',(100,200)))
        self.assertEqual(result.regions[0]['category'],'unrecognized')
        self.assertEqual(result.regions[0]['bbox'],[0,0,100,200])
