"""CUDA layout detector with upstream reading order and pixel-coordinate provenance."""
from pathlib import Path

LAYOUT_SPEC = {'repo':'PaddlePaddle/PP-DocLayoutV3_safetensors','revision':'e4f489dc536556fc1be02b973ba06756e0d4a2ac'}

class GPULayout:
    def __init__(self, cache):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        path=Path(cache)/('models--'+LAYOUT_SPEC['repo'].replace('/','--'))/'snapshots'/LAYOUT_SPEC['revision']
        self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForObjectDetection.from_pretrained(path,local_files_only=True).to('cuda:0').eval()

    def detect(self,image):
        import torch
        inputs=self.processor(images=image,return_tensors='pt').to('cuda:0')
        with torch.inference_mode():outputs=self.model(**inputs)
        result=self.processor.post_process_object_detection(outputs,target_sizes=[image.size[::-1]])[0]
        blocks=[]
        for score,label,box in zip(result['scores'],result['labels'],result['boxes']):
            x0,y0,x1,y1=box.tolist()
            bbox=[max(0,int(x0)),max(0,int(y0)),min(image.width,int(x1+1)),min(image.height,int(y1+1))]
            if bbox[0]>=bbox[2] or bbox[1]>=bbox[3]:raise ValueError('invalid layout box')
            category=self.model.config.id2label[int(label)]
            blocks.append({'bbox':bbox,'category':category,'score':float(score),'coordinate_space':'input_pixels','detector':LAYOUT_SPEC})
        return blocks
