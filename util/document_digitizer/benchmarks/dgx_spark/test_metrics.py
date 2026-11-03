import unittest
from metrics import score, plain, table_cells

class MetricsTests(unittest.TestCase):
    def test_missing_sentence_is_an_error(self):
        c={'reference':'첫 문장입니다. Second paragraph is required.','kind':'text'}
        s=score(c,{'status':'ok','prediction':{'raw':'첫 문장입니다.'}})
        self.assertFalse(s['quality_pass']);self.assertGreater(s['normalized']['missing_chars'],10)
    def test_matching_partial_generation_is_still_failure(self):
        c={'reference':'same','kind':'text'}
        self.assertFalse(score(c,{'status':'truncated','prediction':{'raw':'same'}})['quality_pass'])
    def test_text_and_tables_have_equivalent_markup_normalization(self):
        c={'reference':'항목 | 값\n전압 | 3.30','kind':'table','table_cells':[['항목','값'],['전압','3.30']]}
        s=score(c,{'status':'ok','prediction':{'raw':'<table><tr><th>항목</th><th>값</th></tr><tr><td>전압</td><td>3.30</td></tr></table>'}})
        self.assertEqual(s['normalized']['cer'],0);self.assertEqual(s['table_cell_accuracy'],1)
    def test_structured_content_and_picture_descriptions(self):
        self.assertEqual(plain('[{"category":"text","content":"원문"}]').strip(),'원문')
        self.assertNotIn('invented',plain('<div data-label="Image">invented description</div><p>원문</p>'))


class ProseMetricsTests(unittest.TestCase):
    def test_equivalent_math_formatting_does_not_count_as_prose_loss(self):
        from metrics import prose_blocks
        case={'reference_blocks':[{'category':'text_block','text':r'A sufficiently long description of $x^{2}$ follows here.'}]}
        result=prose_blocks(case,r'A sufficiently long description of $x^2$ follows here.')
        self.assertEqual(result[0]['cer'],0)
    def test_missing_block_does_not_get_credit_from_a_short_suffix(self):
        from metrics import prose_blocks
        case={'reference_blocks':[{'category':'text_block','text':'The entire long paragraph is absent except this end.'}]}
        result=prose_blocks(case,'end.')
        self.assertGreater(result[0]['cer'],.8)

class ResourceMetricsTests(unittest.TestCase):
    def test_missing_allocator_measurement_is_not_zero(self):
        from summarize import aggregate
        row={'metrics':{},'status':'ok','prediction':{'seconds':1}}
        summary=aggregate([row])
        self.assertIsNone(summary['cuda_peak_allocated_gib'])
        self.assertIsNone(summary['process_peak_rss_gib'])
        row['prediction']['cuda_allocated_peak']=1024**3
        self.assertEqual(aggregate([row])['cuda_peak_allocated_gib'],1)

if __name__=='__main__':unittest.main()
