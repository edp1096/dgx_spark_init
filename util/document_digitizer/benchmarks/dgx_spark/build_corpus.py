"""Create a frozen, independently referenced GB10 OCR qualification corpus."""
import argparse
import concurrent.futures
import hashlib
import html
import json
from pathlib import Path
import re
import textwrap
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw, ImageFont, ImageFilter

MDP_REPO='Delores-Lin/MDPBench'
MDP_REVISION='252df132fe1b418dbd5830515ef4b5a06fa7164f'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
SERIF='/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'


def sha(data):return hashlib.sha256(data).hexdigest()

def plain(value):
    value=re.sub(r'<(?:br\s*/?|/?tr|/?td|/?th|/?p|/?div)[^>]*>',' ',value,flags=re.I)
    return html.unescape(re.sub(r'<[^>]+>','',value))

def content(block):return block.get('text') or block.get('latex') or block.get('html') or ''

def ordered(row):
    # Preserve explicit publisher order. Unnumbered page furniture is placed
    # before/after content and this policy is recorded in the manifest.
    def key(b):
        order=b.get('order')
        if order is not None:return (1,order,b.get('anno_id',0))
        return (0 if b['category_type']=='header' else 2,min(b.get('poly',[0,0])[1::2]),b.get('anno_id',0))
    return sorted(row['layout_dets'],key=key)


class Corpus:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'images').mkdir(exist_ok=True)
        (self.root/'source').mkdir(exist_ok=True)
        self.cases=[]

    def add(self,case_id,image,reference,**metadata):
        image=image.convert('RGB')
        if max(image.size)>2048:
            image.thumbnail((2048,2048),Image.Resampling.LANCZOS)
        path=self.root/'images'/f'{case_id}.png';image.save(path)
        case={'id':case_id,'image':str(path.relative_to(self.root)),'image_sha256':sha(path.read_bytes()),
              'size':list(image.size),'reference':reference,'reference_sha256':sha(reference.encode()),
              'max_new_tokens':4096 if metadata.get('kind')=='page' else 2048,
              'timeout_seconds':180,'split':'calibration',**metadata}
        self.cases.append(case)

    def mdp(self,annotations):
        rows=json.loads(Path(annotations).read_text())
        for language in ['ko','jp','zh','zh-CHT','en']:
            candidates=[row for row in rows if re.fullmatch(re.escape(language)+r'_[A-Za-z]+_\d+\.jpg',row['page_info']['image_path'])]
            candidates=[r for r in candidates if 200<=sum(len(plain(content(b))) for b in r['layout_dets'])<=6500]
            def rank(row):
                name=row['page_info']['image_path'];category=name.split('_')[1]
                return ({'book':0,'textbook':1,'academicpaper':2,'paper':2,'report':3}.get(category,4),name)
            candidates.sort(key=rank)
            selected=[]
            used=set()
            for category in ['book','textbook','academicpaper']:
                match=next((r for r in candidates if category in r['page_info']['image_path'] and r['page_info']['image_path'] not in used),None)
                if match:selected.append(match);used.add(match['page_info']['image_path'])
            for row in candidates:
                if len(selected)>=3:break
                if row['page_info']['image_path'] not in used:selected.append(row);used.add(row['page_info']['image_path'])
            if len(selected)!=3:raise ValueError('not enough MDP pages for '+language)
            # Use original pages. Some photographed variants have annotations
            # in a different coordinate frame without a supplied transform.
            # Do not guess a transform or score an invalid crop as OCR failure.
            for index,row in enumerate(selected):
                name=row['page_info']['image_path']
                url=f'https://huggingface.co/datasets/{MDP_REPO}/resolve/{MDP_REVISION}/MDPBench_img_public/'+urllib.parse.quote(name)
                source=self.root/'source'/name
                if not source.exists():
                    with urllib.request.urlopen(url,timeout=60) as response:source.write_bytes(response.read())
                image=Image.open(source).convert('RGB')
                blocks=[b for b in ordered(row) if content(b) and not b.get('ignore') and b['category_type'] not in ('figure','abandon')]
                reference='\n\n'.join(plain(content(b)) for b in blocks)
                cid=f'mdp-{language}-{index+1}'
                fold='holdout' if index==2 else 'calibration'
                metadata={'language':language,'group':'real_document','source':url,'source_license':'Apache-2.0 (dataset declaration)',
                          'reference_kind':'publisher_annotation','reference_order_policy':'publisher_order_then_header_footer_geometry','kind':'page','split':fold,'source_group':Path(name).stem,
                          'reference_blocks':[{'category':b['category_type'],'text':content(b),'poly':b['poly'],'order':b.get('order')} for b in blocks]}
                self.add(cid,image.copy(),reference,**metadata)
                paragraphs=[b for b in blocks if b['category_type'] in ('text_block','text','title') and 30<=len(content(b))<=1800]
                if not paragraphs:raise ValueError('no suitable reference paragraph in '+name)
                paragraph=sorted(paragraphs,key=lambda b:(abs(len(content(b))-400),b.get('anno_id',0)))[0]
                points=paragraph['poly'];box=(max(0,int(min(points[::2]))-3),max(0,int(min(points[1::2]))-3),min(image.width,int(max(points[::2]))+4),min(image.height,int(max(points[1::2]))+4))
                cropped=image.crop(box)
                self.add(cid+'-region',cropped,plain(content(paragraph)),language=language,group='real_region',source=url,
                         source_license=metadata['source_license'],reference_kind='publisher_annotation',kind='text',split=fold,source_group=metadata['source_group'],crop=list(box))

    def synthetic(self):
        texts={
          'ko-clean':('ko','혼합 문서 인식 검증\n한글과 영문, 숫자와 기호를 원문 그대로 읽습니다.\n문서의 순서를 바꾸거나 보이지 않는 내용을 보충하지 않습니다.\n저항 R1 = 1.25 kΩ, 전압 V = 3.3 V, 전류 I = 2.64 mA.\n2026년 10월 29일 · 검증 번호 0187-2049'),
          'ko-blur':('ko','스캔 문서의 작은 글자를 확인합니다.\n각 페이지에는 제목, 본문, 그림과 표가 함께 있습니다.\n인식하지 못한 문장을 임의로 완성하면 안 됩니다.\n처리 시간은 12.5초이고 메모리 사용량은 4.75 GB입니다.'),
          'ja-clean':('jp','文書認識の確認\n日本語と英語が混在するページを読み取ります。\n文字の順序を変えず、見えない内容を追加しないでください。\n抵抗 R1 は 1.25 kΩ、電圧は 3.3 V です。\n番号：0187-2049　日付：2026年10月29日'),
          'zh-clean':('zh','混合语言文档识别\n请按照原文顺序读取文字，不要翻译或补充缺失内容。\n电阻 R1 为 1.25 kΩ，电压为 3.3 V。\n表格中的数字、单位和小数点必须保持不变。\n日期：2026年10月29日　编号：0187-2049'),
          'zh-hant':('zh-CHT','混合語言文件辨識\n請依照原文順序讀取文字，不要翻譯或補充缺失內容。\n電阻 R1 為 1.25 kΩ，電壓為 3.3 V。\n表格中的數字、單位和小數點必須保持不變。\n日期：2026年10月29日　編號：0187-2049'),
          'mixed-clean':('mixed','OCR 비교 / OCR comparison / 文字認識 / 文字识别\n한국어: 원문의 순서를 보존합니다.\n日本語：原文の順序を保持します。\n中文：保留原文的顺序。\nEnglish: Keep the original reading order.\nR = 1.25 kΩ; C = 4.7 μF; T = −12.5 °C'),
          'mixed-skew':('mixed','기술 문서 · Technical document\n入力電圧 / 输入电压 / 입력 전압 = 3.30 V\n消費電力 / 功耗 / 소비 전력 = 12.50 W\n시험 번호: AB-0198 / 試験番号: AB-0198\nDo not invent text outside the image.'),
          'en-small':('en','Small print qualification\nPreserve punctuation, capitalization, and the exact order of words.\nThe circuit contains a 1.25 kΩ resistor and a 4.7 μF capacitor.\nA missing sentence must not be completed from contextual guesses.\nRevision 2026-10-29; sample 0187-2049; tolerance ±0.05%.'),
          'en-clipped':('en','Source boundary test\nThe final visible sentence stops after the words real circuit'),
          'fr-de-accents':('mixed','Caractères accentués et unités\nÉlectricité, résistance, fréquence, température : 12,5 °C.\nGröße, Überprüfung, äußere Spannung und Maßstab.\nDie Spannung beträgt 3,30 V; der Widerstand beträgt 1,25 kΩ.'),
          'numeric-confusions':('mixed','Exact characters\nI l 1 | O 0 | S 5 | B 8 | Z 2\n0.005 0.050 5.000 −12.50 +0.75\nR1 Rl RI R0 RO | μ µ Ω Ω\n한글: 값 갚 갑 / 일본어: 未 末 / 中文: 土 士')}
        font=ImageFont.truetype(FONT,34,index=1)
        for name,(lang,text) in texts.items():
            f=ImageFont.truetype(FONT,22 if name=='en-small' else 34,index=1)
            lines=[]
            for line in text.splitlines():
                current=''
                for char in line:
                    if ImageDraw.Draw(Image.new('RGB',(1,1))).textlength(current+char,font=f)>1080:
                        lines.append(current);current=char
                    else:current+=char
                lines.append(current)
            image=Image.new('RGB',(1200,max(420,90+len(lines)*58)),(249,247,239));draw=ImageDraw.Draw(image)
            for i,line in enumerate(lines):draw.text((55,40+i*58),line,font=f,fill=(22,22,22))
            if name=='ko-blur':image=image.filter(ImageFilter.GaussianBlur(.65))
            if name=='mixed-skew':image=image.rotate(2.0,resample=Image.Resampling.BICUBIC,expand=True,fillcolor=(249,247,239))
            self.add('synthetic-'+name,image,text,language=lang,group='synthetic',source='generated fixture',source_license='project-authored',reference_kind='render_source',kind='text',split='holdout' if name in ('mixed-skew','en-clipped','fr-de-accents') else 'calibration')
        vertical='縦書き文書の検証。原文の順序を保ち、見えない文字を追加しません。図と表の番号を確認します。'
        image=Image.new('RGB',(600,900),'white');draw=ImageDraw.Draw(image)
        for i,char in enumerate(vertical):draw.text((510-(i//15)*65,35+(i%15)*53),char,font=font,fill='black')
        self.add('synthetic-ja-vertical',image,vertical,language='jp',group='synthetic',source='generated fixture',source_license='project-authored',reference_kind='render_source',kind='text',split='holdout')
        for merged in [False,True]:
            rows=[['項目 / 항목','Value','Unit'],['電圧 / 전압','3.30','V'],['抵抗 / 저항','1.25','kΩ'],['容量 / 용량','4.70','μF']]
            image=Image.new('RGB',(1120,550),'white');draw=ImageDraw.Draw(image);top=80 if merged else 20
            if merged:draw.rectangle((20,20,1100,80),outline='black',width=2);draw.text((35,24),'測定結果 / 측정 결과',font=font,fill='black')
            for row,values in enumerate(rows):
                for col,value in enumerate(values):
                    left=[20,560,850][col];right=[560,850,1100][col]
                    draw.rectangle((left,top+row*100,right,top+(row+1)*100),outline='black',width=2)
                    draw.text((left+15,top+row*100+20),value,font=font,fill='black')
            reference=('測定結果 / 측정 결과\n' if merged else '')+'\n'.join(' | '.join(r) for r in rows)
            self.add('synthetic-table-'+('merged' if merged else 'simple'),image,reference,language='mixed',group='synthetic_structure',source='generated fixture',source_license='project-authored',reference_kind='render_source',kind='table',table_cells=rows,merged=merged,split='holdout' if merged else 'calibration')
        mathfont=ImageFont.truetype(SERIF,60)
        image=Image.new('RGB',(1100,300),'white');draw=ImageDraw.Draw(image)
        draw.text((80,100),'I =',font=mathfont,fill='black');draw.text((280,45),'V',font=mathfont,fill='black');draw.line((255,125,355,125),fill='black',width=3);draw.text((280,140),'R',font=mathfont,fill='black');draw.text((930,100),'(2)',font=mathfont,fill='black')
        self.add('synthetic-formula-fraction',image,r'I=\frac{V}{R}',language='math',group='synthetic_structure',source='generated fixture',source_license='project-authored',reference_kind='render_source',kind='formula',equation_label='2')
        image=Image.new('RGB',(1400,240),'white');ImageDraw.Draw(image).text((50,70),'f(x) = ax² + bx + c',font=mathfont,fill='black')
        self.add('synthetic-formula-polynomial',image,r'f(x)=ax^2+bx+c',language='math',group='synthetic_structure',source='generated fixture',source_license='project-authored',reference_kind='render_source',kind='formula',split='holdout')

    def book(self,root):
        root=Path(root)
        def page(n):return json.loads((root/'pages'/f'{n:06d}.json').read_text())
        def image(n):return Image.open(root/page(n)['original_page']).convert('RGB')
        full20='''6 Chapter One
Figure 1.1 Graphical representation of SPICE-compatible simulators. (Reprinted from Successfully Simulating Circuits With SPICE. Used with permission.)
Although thousands of reasons can be given for simulating circuit designs, the majority of them fall into one of the following four categories.
Verifying design theories
Simulation offers the ability to quickly test circuit design theories before a single wire is soldered or mask fabricated. Verifying the theory of a design can be done at different levels, behavioral models, macromodels, and circuit component (transistor) models.
Behavioral models express circuit blocks in mathematical relationships. In behavioral form, simulating an entire system response becomes realizable. Behavioral blocks are easy to construct, and simulate hundreds or thousands of times faster than a circuit at the component level. Behavioral blocks represent the highest level of the simulation hierarchy.
Macromodels express circuit blocks in the form of simplified equivalent circuits. Macromodel circuit elements may include real circuit'''
        self.add('spice-page20',image(20),full20,language='en',group='user_scan',source='Inside SPICE PDF page 20',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='page',figure_count=1)
        cover='RON KIELKOWSKI\nINSIDE SPICE\nOVERCOMING THE OBSTACLES OF CIRCUIT SIMULATION'
        self.add('spice-cover',image(1),cover,language='en',group='user_scan',source='Inside SPICE cover',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='page')
        title='Inside SPICE\nOvercoming the Obstacles of Circuit Simulation\nRon M. Kielkowski\nMcGraw-Hill, Inc.\nNew York San Francisco Washington, D.C. Auckland Bogotá Caracas Lisbon London Madrid Mexico City Milan Montreal New Delhi San Juan Singapore Sydney Tokyo Toronto'
        self.add('spice-title',image(2),title,language='en',group='user_scan',source='Inside SPICE title page',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='page')
        p=page(20)
        caption=next(b for b in p['ordered_blocks'] if b['kind']=='caption')
        self.add('spice-caption20',Image.open(root/caption['original_crop']),full20.splitlines()[1],language='en',group='user_region',source='Inside SPICE figure 1.1 caption',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='text')
        paragraphs=[b for b in p['ordered_blocks'] if b['kind']=='text']
        for index,block in enumerate(paragraphs[:2]):
            truth=[full20.splitlines()[2],full20.splitlines()[4]][index]
            self.add(f'spice-paragraph20-{index+1}',Image.open(root/block['original_crop']),truth,language='en',group='user_region',source='Inside SPICE page 20 paragraph',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='text',split='calibration')
        formula=next(b for b in page(100)['ordered_blocks'] if b['kind']=='formula')
        self.add('spice-formula48',Image.open(root/formula['original_crop']),r'Y(x+1)=Y(x)+\text{step size}*\frac{dY(x+1)}{dx}',language='math',group='user_region',source='Inside SPICE equation 4.8',source_license='user-provided; not redistributed',reference_kind='visually_checked_transcription',kind='formula',equation_label='4.8',split='holdout')
        for n in [5,100,150]:
            self.add(f'spice-audit-{n}',image(n),'',language='en',group='user_scan_audit',source=f'Inside SPICE PDF page {n}',source_license='user-provided; not redistributed',reference_kind='visual_audit_only',kind='page',scoring='audit',split='holdout')

    def native(self,path):
        import pypdfium2
        with pypdfium2.PdfDocument(path) as pdf:
            for n in [20,40,80,120]:
                page=pdf[n-1];textpage=page.get_textpage();reference=textpage.get_text_range();textpage.close()
                bitmap=page.render(scale=400/72);image=bitmap.to_pil().copy();bitmap.close();page.close()
                self.add(f'choson-{n}',image,reference,language='en',group='native_pdf_proxy',source=f'Choson PDF page {n}',source_license='user-provided; not redistributed',reference_kind='embedded_text_proxy_not_manual_gold',kind='page',scoring='proxy',split='holdout')

    def save(self):
        if len(self.cases)!=60:raise ValueError(f'expected 60 cases, got {len(self.cases)}')
        cases=sorted(self.cases,key=lambda c:c['id'])
        payload={'version':1,'scope':'DGX Spark multilingual OCR qualification; not the complete MDPBench benchmark','cases':cases}
        payload['fingerprint']=sha(json.dumps(cases,sort_keys=True,ensure_ascii=False).encode())
        (self.root/'manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
        public={**payload,'cases':[{k:v for k,v in c.items() if k not in ('reference','reference_blocks')} for c in cases]}
        Path(__file__).with_name('corpus_manifest.json').write_text(json.dumps(public,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({'cases':len(cases),'fingerprint':payload['fingerprint'],'path':str(self.root/'manifest.json')}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--mdp',required=True);p.add_argument('--spice',required=True);p.add_argument('--choson',required=True);a=p.parse_args()
    corpus=Corpus(a.output);corpus.mdp(a.mdp);corpus.synthetic();corpus.book(a.spice);corpus.native(a.choson);corpus.save()

if __name__=='__main__':main()
